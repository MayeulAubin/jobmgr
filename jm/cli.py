"""jm command line, daemon and watches. State lives in $JM_HOME (default ~/.jm): config.json (yours), state.json
(jobs, groups, last snapshot; written under the lock by the daemon and the commands), env/ (environments of queued
jobs), watch.json, history.jsonl, daemon_<jobid>.out."""
from __future__ import annotations

import datetime as dt
import getpass
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from . import sched, slurm

try:
    import fcntl
except ImportError:                # Windows: only `jm status <host>` (over ssh) works there, it never takes the lock
    fcntl = None

HOME = Path(os.environ.get('JM_HOME', '~/.jm')).expanduser()
DEFAULTS = {
    'period': 60,                  # s between scheduling cycles
    'night': [20, 7],              # night = [start hour, end hour]
    'weekend': None,               # [[weekday, hour], [weekday, hour]], Monday = 0; default Fri night -> Mon morning
    'limits': {},                  # running caps of jm jobs: {class: {day: n, night: n, weekend: n}}, absent = no cap
    'classes': {},                 # {class: {partitions: [...], qos: ..., count: jobs|gpus|nodes, node: {...}}}
    'submit_limits': {},           # override of sacctmgr MaxSubmitPU per QOS
    'hand_room': 0.10,             # fraction of each submit limit left to hand-submitted jobs
    'now_reserve': 0.05,           # further fraction kept free from queue feeding for `submit --now`
    'capture_at': 0.99,            # capture hand jobs when a QOS reaches this fraction of its limit
    'groups': {},                  # {group: {prio: n, match: regex on "<job name> <command>"}}
    'capture_prio': 1000,          # captured jobs whose group has no priority
    'auto_capture': False,         # adopt every job submitted without jm at each cycle (jm as the only master)
    'now_prio': 500,               # default priority of `submit --now` jobs (only matters for what they may evict)
    'stall_after_min': 20,         # pending longer than this (waiting for resources) = stalled
    'max_stalled_frac': 0.25,      # stalled jobs kept in Slurm as probes, as a fraction of the cap (min one job)
    'stall_backoff_min': 60,       # a stalled job sent back to the queue waits this long before resubmission
    'array_chunk': 20,
    'submit_per_cycle': 50,
    'default_time_min': 60,
    'retries': 0,
    'watch_period': 1800,
    'daily_hour': 8,
    'mail': False,                 # mails (restarts, captures, failures, daily status) are opt-in
    'mail_to': '',
    'keep_done_days': 7,
    'daemon': {'partition': '', 'qos': '', 'account': '', 'time': '1-00:00:00', 'mem': '1G',
               'max_runtime_h': 23,   # resubmits itself (afterany) after max_runtime_h
               'login': False},       # true: a detached process on this login node instead (no Slurm job)
    'watches': [],
    'test_lane': {},               # {class: units} above the cap for approved short jobs (`jm approve`)
    'test_max_minutes': 60,        # time limit of a job that may use the test lane
}
USER = getpass.getuser()


def config():
    cfg = json.loads(json.dumps(DEFAULTS))
    p = HOME / 'config.json'
    if p.exists():
        for k, v in json.loads(p.read_text()).items():
            if k == 'daemon':
                cfg[k].update(v)              # partial daemon block keeps the other defaults
            else:
                cfg[k] = v
    return cfg


@contextmanager
def locked():
    if fcntl is None:
        raise SystemExit('jm: no fcntl on this system (Windows): only `jm status <host>` works here')
    HOME.mkdir(parents=True, exist_ok=True)
    with open(HOME / 'lock', 'a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def load():
    try:
        return json.loads((HOME / 'state.json').read_text())
    except FileNotFoundError:
        return {'seq': 0, 'jobs': {}, 'groups': {}, 'finished': {}}


def save(st, name='state.json'):
    tmp = HOME / f'.{name}.{os.getpid()}'
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, HOME / name)


def log(msg):
    print(f'{dt.datetime.now():%F %T} {msg}', file=sys.stderr, flush=True)


def mail(cfg, subject, body):
    log(f'{"MAIL" if cfg["mail"] else "event"}: {subject}')
    if not cfg['mail']:
        return
    try:
        subprocess.run(['mail', '-s', f'[jm {os.uname().nodename.split(".")[0]}] {subject}', cfg['mail_to'] or USER],
                       input=body, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        log(f'mail failed: {e}')


def limits_of(cfg):
    lim = slurm.qos_submit_limits()
    lim.update(cfg['submit_limits'])
    return lim


def save_env():
    blob = json.dumps(dict(os.environ), sort_keys=True)
    h = hashlib.sha1(blob.encode()).hexdigest()[:16]
    p = HOME / 'env' / f'{h}.json'
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(blob)
    return h


# ---- submission -----------------------------------------------------------------------------------------------------

def new_jobs(st, cfg, args, cwd, group=None, prio=None, after=(), retries=None, chunk=True):
    """jm records of one submission (an array beyond array_chunk tasks is split, one record per chunk)."""
    spec = slurm.job_spec(args, cwd)
    cls = sched.classify(spec.get('partition', ''), cfg)
    qos = spec.get('qos') or cfg['classes'].get(cls, {}).get('qos', 'normal')
    rest = slurm.split_args(args)[1]
    name = spec.get('job-name') or (Path(rest[0]).name if rest else 'wrap')
    cmd = str(Path(cwd, rest[0])) if rest else ''
    group = group or sched.group_for(name, cmd, cfg) or name
    t = slurm.parse_time(spec['time']) if spec.get('time') else cfg['default_time_min']
    res = slurm.resources(spec)
    w = sched.weight(cls, res, cfg)
    arrays = [None]
    if spec.get('array'):
        arrays = [spec['array']]
        if chunk:
            caps = [int(v / w) for v in cfg['limits'].get(cls, {}).values()]
            arrays = slurm.split_array(spec['array'], max(1, min([cfg['array_chunk']] + caps)))
    env = save_env()
    out = []
    for a in arrays:
        st['seq'] += 1
        jid = str(st['seq'])
        n = len(slurm.array_ids(a)) if a else 1
        thr = slurm.array_throttle(a) if a else None
        st['jobs'][jid] = dict(id=jid, seq=st['seq'], group=group, name=name, cmd=cmd, state='queued', slurm_id=None,
                               cls=cls, part=spec.get('partition', ''), qos=qos, n=n, w=w, gpus=res['gpus'],
                               run_units=min(n, thr or n) * w, time=t, prio=prio,
                               after=list(after), retries=cfg['retries'] if retries is None else retries,
                               args=list(args), array=a if len(arrays) > 1 else None, cwd=cwd, env=env,
                               user_throttle=thr,
                               queued=time.time())
        out.append(jid)
    return out


def sbatch(j):
    """Submit a jm record. Returns the Slurm id; raises SlurmError."""
    args = slurm.with_array(j['args'], j['array']) if j.get('array') else j['args']
    env = None
    if j.get('env'):
        env = json.loads((HOME / 'env' / f'{j["env"]}.json').read_text())
    p = slurm.run(['sbatch', '--parsable'] + args, env=env, cwd=j['cwd'], check=False)
    if p.returncode:
        raise slurm.SlurmError(p.stderr.strip()[-500:])
    sid = p.stdout.strip().split(';')[0]
    if not sid.isdigit():                          # e.g. --help/--usage: sbatch exits 0 and prints text, no job
        raise slurm.SlurmError(f'sbatch returned no job id: {p.stdout.strip()[:200]}')
    return sid


def evict(st, j):
    """Back to the jm queue. The intent is saved before the scancel: a crash in between loses nothing."""
    j['evicting'] = True
    save(st)
    slurm.run(['scancel', j['slurm_id']], check=False)
    log(f'evict {j["id"]} ({j["name"]}, slurm {j["slurm_id"]}) back to the queue')
    j.update(state='queued', slurm_id=None, held=False, throttle=None, evicting=False, lane=False)
    save(st)


def cmd_submit(argv):
    """jm submit [-g GROUP] [--prio N] [--after ID,ID] [--retries N] [--now [--wait SEC]] [--] <sbatch args>"""
    o = {'group': None, 'prio': None, 'after': [], 'retries': None, 'now': False, 'wait': 0}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--':
            i += 1; break
        if a in ('-g', '--group'):
            o['group'] = argv[i + 1]
        elif a == '--prio':
            o['prio'] = float(argv[i + 1])
        elif a == '--after':
            o['after'] = argv[i + 1].split(',')
        elif a == '--retries':
            o['retries'] = int(argv[i + 1])
        elif a == '--wait':
            o['wait'] = float(argv[i + 1])
        elif a == '--now':
            o['now'] = True; i += 1; continue
        else:
            break
        i += 2
    args, cwd, cfg = argv[i:], os.getcwd(), config()
    if not args:
        print(cmd_submit.__doc__, file=sys.stderr); return 2
    if not o['now']:
        with locked():
            st = load()
            ids = new_jobs(st, cfg, args, cwd, o['group'], o['prio'], o['after'], o['retries'])
            save(st)
        print(' '.join(ids))
        return 0
    return submit_now(cfg, args, cwd, o)


def submit_now(cfg, args, cwd, o):
    """Submit at once, outside the queue. Needs submit room only (not the running cap): evicts lower-priority queued
    jm work from Slurm to make room; waits (polling) only if that is not enough. Exit 75 after --wait SEC."""
    parsable = '--parsable' in args
    deadline = time.time() + o['wait'] if o['wait'] else None
    while True:
        with locked():
            st = load()
            limits = limits_of(cfg)
            tasks = slurm.squeue(USER)
            [jid] = new_jobs(st, cfg, args, cwd, o['group'], o['prio'], (), 0, chunk=False)
            j = st['jobs'][jid]
            j.update(fixed=True, env=None, prio=o['prio'], prio_default=cfg['now_prio'])
            q = j['qos']
            used = sum(t['qos'] == q for t in tasks)
            need = used + j['n'] - sched.now_cap(limits.get(q), cfg)
            ev = sched.to_evict(st, tasks, cfg, limits, q, need, below=sched.prio(j, cfg['groups'])) if need > 0 else []
            if need <= 0 or ev:
                for e in ev:
                    evict(st, e)
                try:
                    sid = sbatch(j)
                except slurm.SlurmError as e:
                    del st['jobs'][jid]
                    if ev:
                        save(st)
                    print(f'sbatch: {e}', file=sys.stderr); return 1
                j.update(state='slurm', slurm_id=sid, since=time.time(), submitted=time.time())
                save(st)
                print(sid if parsable else f'Submitted batch job {sid}')
                return 0
        if j['n'] > sched.now_cap(limits.get(q), cfg):
            print(f'jm: {j["n"]} tasks can never fit QOS {q}', file=sys.stderr); return 2
        if deadline and time.time() > deadline:
            print(f'jm: no submit room in QOS {q} ({used} used), giving up', file=sys.stderr); return 75
        time.sleep(30)


# ---- daemon ---------------------------------------------------------------------------------------------------------

FAIL = ('FAILED', 'TIMEOUT', 'NODE_FAIL', 'OUT_OF_MEMORY', 'BOOT_FAIL', 'DEADLINE', 'PREEMPTED')


def reconcile(st, tasks, now):
    """Jobs that left the queue: done / failed (retried if retries left) / cancelled."""
    live = {t['master'] for t in tasks}
    gone = {j['slurm_id']: j for j in st['jobs'].values() if j['state'] == 'slurm' and j['slurm_id'] not in live}
    states = slurm.sacct_states(gone) if gone else {}
    for sid, j in gone.items():
        if j.get('evicting'):                    # crashed between saving an eviction and finishing it
            j.update(state='queued', slurm_id=None, held=False, throttle=None, evicting=False)
            continue
        s = [x for x in states.get(sid, []) if x not in ('PENDING', 'RUNNING', 'REQUEUED')]
        if not s:
            j['missing'] = j.get('missing', 0) + 1
            if j['missing'] >= 5:
                j.update(state='gone', ended=now)
            continue
        if all(x == 'COMPLETED' for x in s):
            j.update(state='done', ended=now)
        elif any(x in FAIL for x in s) and j.get('retries', 0) > 0 and j.get('args'):
            log(f'retry {j["id"]} ({j["name"]}): {sid} ended {sorted(set(s))}')
            j.update(state='queued', slurm_id=None, retries=j['retries'] - 1, held=False)
        else:
            j.update(state='failed' if any(x in FAIL for x in s) else 'cancelled', ended=now, slurm_states=sorted(set(s)))
    for j in st['jobs'].values():
        if j['state'] == 'queued' and sched.deps_state(j, st['jobs'], st['finished']) == 'broken':
            j.update(state='blocked', ended=now)


def purge(st, now, cfg):
    """Finished jobs older than keep_done_days -> history.jsonl; unused env files removed."""
    old = [j for j in st['jobs'].values() if j.get('ended') and now - j['ended'] > cfg['keep_done_days'] * 86400]
    if old:
        with open(HOME / 'history.jsonl', 'a') as f:
            for j in old:
                f.write(json.dumps(j) + '\n')
                st['finished'][j['id']] = j['state']
                del st['jobs'][j['id']]
        used = {j.get('env') for j in st['jobs'].values()}
        for p in (HOME / 'env').glob('*.json'):
            if p.stem not in used:
                p.unlink()


def cycle(cfg, dry=False):
    """One scheduling pass. Returns (actions, notes to mail)."""
    now, notes = time.time(), []
    with locked():
        st = load()
        limits = limits_of(cfg)
        tasks = slurm.squeue(USER)
        reconcile(st, tasks, now)
        cap = sched.capture(st, tasks, cfg, limits, now, force=cfg['auto_capture'])
        if cap:
            names = sorted({st['jobs'][i]['name'] for i in cap})
            notes.append((f'captured {len(cap)} hand-submitted jobs', ' '.join(names)))
            ev = sched.overflow_evictions(st, tasks, cfg, limits)
            for j in ev:
                if dry:
                    log(f'[dry] evict {j["id"]} {j["name"]}')
                else:
                    tasks = [t for t in tasks if t['master'] != j['slurm_id']]
                    evict(st, j)
        acts = sched.schedule(st, tasks, now, cfg, limits)
        req = sorted({act[1] for act in acts if act[0] == 'request'}, key=int)
        for jid in set(req) - set(st.get('requests', [])):
            j = st['jobs'][jid]
            notes.append((f'test lane request: {jid} ({j["name"]}, {j["cls"]}, {mins(j["time"])}) waits for the cap',
                          f'jm approve {jid}   (or: jm approve group:{j["group"]} / jm approve all)'))
        if not dry:
            st['requests'] = req
        for act in acts:
            a, jid = act[0], act[1]
            j = st['jobs'][jid]
            if a == 'request':
                continue
            if dry:
                log(f'[dry] {a} {jid} {j["name"]} ({j["group"]}, {j["n"]} tasks){" -> %s" % act[2] if len(act) > 2 else ""}')
                continue
            try:
                if a == 'lane':
                    j['lane'] = act[2]
                    log(f'{jid} {j["name"]} {"in" if act[2] else "out of"} the test lane')
                elif a == 'requeue':
                    j['not_before'] = now + cfg['stall_backoff_min'] * 60
                    evict(st, j)
                elif a == 'submit':
                    j.update(state='slurm', slurm_id=sbatch(j), since=time.time(), submitted=time.time(), held=False)
                    log(f'submit {jid} {j["name"]} -> {j["slurm_id"]}')
                elif a == 'throttle':
                    p = slurm.run(['scontrol', 'update', f'JobId={j["slurm_id"]}', f'ArrayTaskThrottle={act[2]}'],
                                  check=False)
                    if p.returncode and 'already finished' not in p.stderr:   # finished tasks refuse, the rest is set
                        raise slurm.SlurmError(p.stderr.strip()[-500:])
                    j['throttle'] = act[2]
                    log(f'throttle {jid} {j["name"]} ({j["slurm_id"]}) -> {act[2]} tasks at once')
                else:
                    p = slurm.run(['scontrol', a, j['slurm_id']], check=False)
                    if p.returncode and 'already finished' not in p.stderr:   # arrays: finished tasks refuse, rest done
                        raise slurm.SlurmError(p.stderr.strip()[-500:])
                    j['held'] = a == 'hold'
                    if a == 'release':
                        j['since'] = time.time()
                    log(f'{a} {jid} {j["name"]} ({j["slurm_id"]})')
                save(st)                         # every action on disk at once: a restart resumes exactly
            except slurm.SlurmError as e:
                log(f'{a} {jid} failed: {e}')
                j['errors'] = j.get('errors', 0) + 1
                if a == 'submit' and j['errors'] >= 5:
                    j.update(state='failed', ended=now, error=str(e))
                    notes.append((f'job {jid} ({j["name"]}) refused 5 times by sbatch', str(e)))
        parts = sorted({p for d in cfg['classes'].values() for p in d.get('partitions', [])})
        st['snap'] = sched.snapshot(st, tasks, now, cfg, limits, slurm.partition_usage(parts) if parts else None)
        st['daemon'] = dict(job=os.environ.get('SLURM_JOB_ID') or f'pid {os.getpid()}', host=os.uname().nodename, beat=now, period=cfg['period'])
        purge(st, now, cfg)
        if not dry:
            save(st)
    return acts, notes, st['snap']


def sh(cmd, timeout=900):
    p = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)[-4000:]


def run_watches(cfg, tasks):
    """Watches of long job chains. Each watch: name, jobs (substring of job name or command path: alive if one is
    queued), done / stop (commands, exit 0 = complete / stopped), key (command printing the current chain step),
    restart (command), max_restarts (default 3). Dead twice in a row -> restart, at most max_restarts per key."""
    try:
        ws = json.loads((HOME / 'watch.json').read_text())
    except FileNotFoundError:
        ws = {}
    for w in cfg['watches']:
        s = ws.setdefault(w['name'], {'restarts': {}})
        try:
            if w.get('done') and sh(w['done'])[0] == 0:
                if not s.get('complete'):
                    s['complete'] = True; mail(cfg, f'{w["name"]} complete', '')
                continue
            if w.get('stop'):
                rc, out = sh(w['stop'])
                if rc == 0:
                    if s.get('stopped') != out:
                        s['stopped'] = out; mail(cfg, f'{w["name"]} STOPPED', out)
                    continue
                s.pop('stopped', None)
            if any(w['jobs'] in t['name'] or w['jobs'] in t['cmd'] for t in tasks):
                s['dead'] = False; continue
            if not s.get('dead'):
                s['dead'] = True; log(f'watch {w["name"]}: no job in the queue (1st sighting)'); continue
            s['dead'] = False
            key = sh(w['key'])[1].strip() if w.get('key') else ''
            n = s['restarts'].get(key, 0)
            if n >= w.get('max_restarts', 3):
                if s.get('gaveup') != key:
                    s['gaveup'] = key; mail(cfg, f'{w["name"]} DEAD at {key}, restarts used', '')
                continue
            s['restarts'][key] = n + 1
            out = sh(w['restart'])[1]
            mail(cfg, f'{w["name"]} restarted at {key} ({n + 1}/{w.get("max_restarts", 3)})', out)
        except Exception:
            log(f'watch {w["name"]}: {traceback.format_exc()}')
    save(ws, 'watch.json')


def login_daemon():
    """(host, pid, alive) of the login-node daemon from daemon.pid; alive is None when it runs on another host."""
    try:
        host, pid = (HOME / 'daemon.pid').read_text().split()
    except (FileNotFoundError, ValueError):
        return None
    if host != os.uname().nodename:
        return host, int(pid), None
    try:
        os.kill(int(pid), 0)
        return host, int(pid), True
    except ProcessLookupError:
        return host, int(pid), False


def start_daemon(cfg, after=None):
    d = cfg['daemon']
    exe = f'{sys.executable} {Path(sys.argv[0]).resolve()} daemon'
    if d['login']:                       # e.g. clusters where only login nodes may submit (AllocNodes)
        with open(HOME / 'daemon_login.out', 'a') as out:
            p = subprocess.Popen(exe.split(), stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True,
                                 env=dict(os.environ, JM_HOME=str(HOME)))
        (HOME / 'daemon.pid').write_text(f'{os.uname().nodename} {p.pid}\n')
        return f'pid {p.pid} on {os.uname().nodename} (log {HOME / "daemon_login.out"})'
    args = ['sbatch', '--parsable', '-J', 'jm_daemon', '-c', '1', '--mem', d['mem'], '-t', d['time'],
            '-o', str(HOME / 'daemon_%j.out'), f'--export=ALL,JM_HOME={HOME}']
    for opt, k in (('-p', 'partition'), ('--qos', 'qos'), ('-A', 'account')):
        args += [opt, d[k]] if d[k] else []
    args += [f'--dependency=afterany:{after}'] if after else []
    return slurm.run(args + ['--wrap', f'exec {exe}']).stdout.strip()


def cmd_daemon(argv):
    start, last_watch, fails, cfg = time.time(), 0.0, 0, config()
    log(f'jm daemon on {os.uname().nodename}, JM_HOME={HOME}')
    while True:
        cfg = config()
        try:
            _, notes, _ = cycle(cfg)
            fails = 0
            for n in notes:
                mail(cfg, *n)
        except Exception:
            fails += 1
            log(traceback.format_exc())
            if fails == 10:
                mail(cfg, 'cycle failing 10 times in a row', traceback.format_exc())
        if cfg['watches'] and time.time() - last_watch >= cfg['watch_period']:
            last_watch = time.time()
            try:
                run_watches(cfg, slurm.squeue(USER))
            except Exception:
                log(traceback.format_exc())
        today = dt.date.today().isoformat()
        last = (HOME / 'last_daily').read_text() if (HOME / 'last_daily').exists() else ''
        if dt.datetime.now().hour >= cfg['daily_hour'] and last != today:
            (HOME / 'last_daily').write_text(today)
            mail(cfg, f'daily status {today}', render(status_data()))
        if not cfg['daemon']['login'] and time.time() - start > cfg['daemon']['max_runtime_h'] * 3600:
            sid = start_daemon(cfg, after=os.environ.get('SLURM_JOB_ID'))
            log(f'time limit near: successor {sid} submitted, exiting')
            return 0
        time.sleep(cfg['period'])


def cmd_capture(argv):
    """jm capture [--pin] [--holds] [--dry-run] [NAME]: adopt your queued jobs that jm does not manage yet (on a
    partition of a
    known class; NAME: only jobs whose name contains it). They become jm jobs (group = job name, priority
    capture_prio) and count in the running caps; pending ones that do not fit get held, unless --pin (counted, never
    held). --holds: take over the holds you set (jm then releases those jobs when they fit; without it they stay
    held until you release them). --dry-run: show what would be captured and done."""
    dry, pin, holds = '--dry-run' in argv, '--pin' in argv, '--holds' in argv
    match = next((a for a in argv if not a.startswith('-')), None)
    cfg, now = config(), time.time()
    with locked():
        st = load()
        tasks = slurm.squeue(USER)
        limits = limits_of(cfg)
        new = sched.capture(st, tasks, cfg, limits, now, force=True, match=match, pin=pin, holds=holds,
                            throttles=slurm.array_throttles(USER))
        acts = sched.schedule(st, tasks, now, cfg, limits)
        by = {}
        for i in new:
            by.setdefault(st['jobs'][i]['group'], []).append(st['jobs'][i]['slurm_id'])
        for g, sids in sorted(by.items()):
            print(f'{"would capture" if dry else "captured"} {g}: {" ".join(sids)}')
        verb = 'would' if dry else 'will'
        for act in acts:
            j = st['jobs'][act[1]]
            if act[1] not in new:
                continue
            if act[0] == 'hold':
                print(f'  next cycle {verb} hold {j["name"]} {j["slurm_id"]} (does not fit the {j["cls"]} cap)')
            elif act[0] == 'release':
                print(f'  next cycle {verb} release {j["name"]} {j["slurm_id"]}')
            elif act[0] == 'throttle':
                print(f'  next cycle {verb} let {act[2]} tasks of {j["name"]} {j["slurm_id"]} run at once')
        if not new:
            print('nothing to capture')
        if not dry:
            save(st)
    return 0


def cmd_start(argv):
    """jm start [--capture [--pin] [NAME]]: submit the daemon (--capture: first adopt the existing jobs, see capture)"""
    cfg = config()
    if cfg['daemon']['login']:
        ld = login_daemon()
        if ld and ld[2] is not False:
            print(f'jm daemon already running? pid {ld[1]} on {ld[0]} (daemon.pid)'); return 1
    sq = slurm.run(['squeue', '-u', USER, '-h', '-n', 'jm_daemon', '-o', '%i %T']).stdout.split()
    if sq:
        print(f'jm daemon already queued: {" ".join(sq)}'); return 1
    if '--capture' in argv:
        cmd_capture([a for a in argv if a != '--capture'])
    print(f'jm daemon started: {start_daemon(cfg)}')
    return 0


def cmd_stop(argv):
    ld = login_daemon()
    if ld and ld[2] is None:
        print(f'jm daemon runs on {ld[0]} (pid {ld[1]}): run jm stop there'); return 1
    if ld and ld[2]:
        os.kill(ld[1], 15)
        (HOME / 'daemon.pid').unlink()
        print(f'stopped pid {ld[1]}')
    if config()['daemon']['login']:
        return 0
    return slurm.run(['scancel', '-u', USER, '-n', 'jm_daemon'], check=False).returncode


def cmd_cycle(argv):
    acts, notes, snap = cycle(config(), dry='--dry-run' in argv)
    for n in notes:
        log(f'note: {n[0]}: {n[1][:300]}')
    log(f'{len(acts)} actions')
    if '--dry-run' in argv:
        print(render(dict(home=str(HOME), host=os.uname().nodename, now=time.time(), daemon=None, snap=snap)))
    return 0


# ---- user commands --------------------------------------------------------------------------------------------------

def targets(st, spec):
    if spec.startswith('group:'):
        g = spec[6:]
        return [j for j in st['jobs'].values() if j['group'] == g]
    return [st['jobs'][i] for i in spec.split(',') if i in st['jobs']]


def cmd_cancel(argv):
    """jm cancel ID[,ID..]|group:NAME"""
    with locked():
        st = load()
        for j in targets(st, argv[0]):
            if j['state'] == 'slurm':
                slurm.run(['scancel', j['slurm_id']], check=False)
            if j['state'] in ('slurm', 'queued'):
                j.update(state='cancelled', ended=time.time())
        save(st)
    return 0


def cmd_prio(argv):
    """jm prio ID[,ID..]|group:NAME N   (group:NAME sets the group priority in config.json; jobs without their own
    priority follow it)"""
    with locked():
        st = load()
        if argv[0].startswith('group:'):
            p = HOME / 'config.json'
            user = json.loads(p.read_text()) if p.exists() else {}
            user.setdefault('groups', {}).setdefault(argv[0][6:], {})['prio'] = float(argv[1])
            tmp = HOME / f'.config.json.{os.getpid()}'
            tmp.write_text(json.dumps(user, indent=1) + '\n')
            os.replace(tmp, p)
        else:
            for j in targets(st, argv[0]):
                j['prio'] = float(argv[1])
        save(st)
    return 0


def cmd_approve(argv):
    """jm approve [all|ID|group:NAME] [--hours H]: let these short jobs use the test lane (config test_lane), until
    the next window change by default. jm revoke all|ID|group:NAME withdraws an approval."""
    hours = None
    if '--hours' in argv:
        i = argv.index('--hours')
        hours, argv = float(argv[i + 1]), argv[:i] + argv[i + 2:]
    what = argv[0] if argv else 'all'
    cfg, now = config(), time.time()
    if not cfg['test_lane']:
        print('jm: no test lane in the config (test_lane: {class: units})', file=sys.stderr); return 2
    if hours is not None:
        until = now + hours * 3600
    else:
        b = sched.boundaries(dt.datetime.fromtimestamp(now), cfg['night'], cfg['weekend'])
        until = b[0][0] if b else now + 12 * 3600
    with locked():
        st = load()
        st['approvals'] = [a for a in st.get('approvals', []) if a['until'] > now and a['what'] != what]
        st['approvals'].append(dict(what=what, until=until))
        save(st)
    print(f'approved {what} for the test lane until {dt.datetime.fromtimestamp(until):%a %H:%M}')
    return 0


def cmd_revoke(argv):
    with locked():
        st = load()
        n = len(st.get('approvals', []))
        st['approvals'] = [a for a in st.get('approvals', []) if a['what'] != argv[0]]
        save(st)
    print(f'revoked {n - len(st["approvals"])} approval(s)')
    return 0


def cmd_ls(argv):
    """jm ls [-a] [group]   (-a: finished jobs too)"""
    st, groups = load(), config()['groups']
    allj = '-a' in argv
    g = [a for a in argv if a != '-a']
    rows = [j for j in st['jobs'].values() if (allj or j['state'] in ('queued', 'slurm')) and (not g or j['group'] == g[0])]
    print(f'{"id":>6} {"group":<16} {"name":<20} {"state":<9} {"slurm":<12} {"prio":>6} {"tasks":>5} {"time":>6}')
    for j in sorted(rows, key=lambda j: (-sched.prio(j, groups), j['seq'])):
        st_ = j['state'] + ('/held' if j.get('held') else '') + ('*' if j.get('pinned') or j.get('fixed') else '')
        print(f'{j["id"]:>6} {j["group"][:16]:<16} {j["name"][:20]:<20} {st_:<9} {j.get("slurm_id") or "-":<12} '
              f'{sched.prio(j, groups):>6g} {j["n"]:>5} {j["time"] or "inf":>6}')
    return 0


def status_data():
    st, now = load(), time.time()
    keep = ('id', 'group', 'name', 'state', 'slurm_id', 'n', 'w', 'gpus', 'cls', 'part', 'time', 'held', 'pinned', 'fixed',
            'captured',
            'submitted', 'queued', 'ended', 'not_before', 'after', 'error', 'slurm_states')
    jobs = [dict({k: j.get(k) for k in keep}, prio=sched.prio(j, config()['groups'])) for j in st['jobs'].values()
            if j['state'] in ('queued', 'slurm') or now - (j.get('ended') or 0) < 86400]
    return dict(home=str(HOME), host=os.uname().nodename, now=now, daemon=st.get('daemon'), snap=st.get('snap'),
                jobs=jobs)


def ago(now, t):
    if not t:
        return ''
    m = int(max(0, now - t) // 60)
    return f'{m}m' if m < 60 else f'{m // 60}h{m % 60:02d}' if m < 1440 else f'{m // 1440}d{m % 1440 // 60}h'


def mins(m):
    return 'inf' if m is None else f'{m // 60}:{m % 60:02d}' if m < 1440 else f'{m // 1440}-{m % 1440 // 60:02d}'


def job_rows(d):
    """One row per job in Slurm or ended badly, one per group for its queued jobs."""
    now, live = d['now'], (d.get('snap') or {}).get('jobs', {})
    rows, queued = [], {}
    for j in d.get('jobs', []):
        if j['state'] == 'queued':
            q = queued.setdefault(j['group'], dict(j, ids=[], n=0, wait=0))
            q['ids'].append(int(j['id'])); q['n'] += j['n']; q['prio'] = max(q['prio'], j['prio'])
            q['wait'] += bool(j.get('not_before') and j['not_before'] > now)
            continue
        v = live.get(j['id'], {})
        mark = ('c' if j.get('captured') else '') + ('*' if j.get('pinned') or j.get('fixed') else '')
        if j['state'] == 'slurm':
            stt = 'RUN' if v.get('running') else 'HELD' if v.get('held') else 'PEND'
            info = v.get('reason', '')
        else:
            stt = j['state'].upper()
            info = j.get('error') or ' '.join(j.get('slurm_states') or [])
        rows.append(dict(order=0 if j['state'] == 'slurm' else 2, id=j['id'], group=j['group'], name=j['name'],
                         st=stt + mark, slurm=j.get('slurm_id') or '', prio=f'{j["prio"]:g}', R=v.get('running', ''),
                         P=v.get('pending', ''), H=v.get('held', ''), tasks=j['n'], gpu=j.get('gpus') or '',
                         unit=f'{j.get("w") or 1:g}',
                         part=j.get('part') or '', limit=mins(j['time']),
                         age=ago(now, j.get('ended') if j['state'] != 'slurm' else j.get('submitted')), info=info))
    for g, q in queued.items():
        ids = sorted(q['ids'])
        info = [f'{q["wait"]} in backoff'] if q['wait'] else []
        info += [f'after {",".join(q["after"])}'] if q.get('after') else []
        rows.append(dict(order=1, id=f'{ids[0]}' + (f'..{ids[-1]}' if len(ids) > 1 else ''), group=g, name=q['name'],
                         st='QUEUED', slurm=f'{len(ids)} jobs', prio=f'{q["prio"]:g}', R='', P='', H='', tasks=q['n'],
                         gpu=q.get('gpus') or '', unit=f'{q.get("w") or 1:g}', part=q.get('part') or '', limit=mins(q['time']),
                         age=ago(now, q.get('queued')), info=' '.join(info)))
    for sid, h in ((d.get('snap') or {}).get('hand') or {}).items():
        st = 'RUN' if h['running'] else 'HELD' if h['held'] else 'PEND'
        rows.append(dict(order=3, id='-', group='(hand)', name=h['name'], st=st + 'h', slurm=sid, prio='-',
                         R=h['running'], P=h['pending'], H=h['held'], tasks=h['running'] + h['pending'] + h['held'],
                         gpu=h['gpus'] or '', unit='' if h.get('w') is None else f'{h["w"]:g}', part=h['part'], limit=mins(h['limit']), age='',
                         info=h['reason']))
    merged = {}                                  # jobs with the same group, name, state, priority: one row
    for r in rows:
        k = (r['order'], r['group'], r['name'], r['st'], r['prio'], r['part'])
        m = merged.get(k)
        if m is None:
            merged[k] = dict(r, nj=1, ids=[r['id']])
            continue
        m['nj'] += 1; m['ids'].append(r['id'])
        for c in ('R', 'P', 'H', 'tasks'):
            m[c] = (m[c] or 0) + (r[c] or 0)
        m['info'] = m['info'] or r['info']
    for m in merged.values():
        if m['nj'] > 1:
            m['slurm'] = f'{m["nj"]} jobs'
            ids = sorted(int(i) for i in m['ids'] if str(i).isdigit())
            m['id'] = f'{ids[0]}..{ids[-1]}' if ids else '-'
    return sorted(merged.values(), key=lambda r: (r['order'], -float(r['prio']) if r['prio'] != '-' else 0,
                                                  r['group'], r['name'], r['st'], str(r['id'])))


# (key, header, drop rank: higher is dropped first when too wide, 0 never; flexible width)
COLS = [('id', 'ID', 0, False), ('group', 'GROUP', 0, True), ('name', 'NAME', 3, True), ('st', 'STATE', 0, False),
        ('slurm', 'SLURM', 5, False), ('prio', 'PRIO', 0, False), ('R', 'R', 0, False), ('P', 'P', 0, False),
        ('H', 'H', 4, False), ('tasks', 'TASKS', 6, False), ('gpu', 'GPU', 8, False), ('unit', 'UNIT/TASK', 7, False),
        ('part', 'PARTITION', 10, False), ('limit', 'LIMIT', 9, False), ('age', 'AGE', 2, False), ('info', 'INFO', 1, True)]


def table(rows, width):
    # a cell is one line of at most 60 chars: a junk value (e.g. a stored error text) must not blow up the layout
    rows = [{k: (str(v).splitlines() or [''])[0][:60] for k, v in r.items()} for r in rows]
    cols = list(COLS)
    W = {k: max([len(h)] + [len(str(r[k])) for r in rows]) for k, h, _, _ in cols}
    def used(w):
        return sum(w[c[0]] for c in cols) + 2 * (len(cols) - 1)
    # drop columns only while the table cannot fit with flexible columns at 14, then shrink those from full width
    while used({c[0]: min(W[c[0]], 14) if c[3] else W[c[0]] for c in cols}) > width \
            and any(c[2] for c in cols):
        cols.remove(max(cols, key=lambda c: c[2]))
    while used(W) > width:
        flex = [c for c in cols if c[3] and W[c[0]] > len(c[1]) + 2]
        if not flex:
            break
        W[max(flex, key=lambda c: W[c[0]])[0]] -= 1
    def fmt(vals):
        return '  '.join(str(v)[:W[c[0]]].ljust(W[c[0]]) for c, v in zip(cols, vals)).rstrip()
    return [fmt([c[1] for c in cols])] + [fmt([r[c[0]] for c in cols]) for r in rows]


def render(d, width=120, height=None):
    out = [f'jm@{d["host"].split(".")[0]}']
    dm, s = d.get('daemon'), d.get('snap')
    if not dm:
        out[0] += ': daemon never ran'
    else:
        age = d['now'] - dm['beat']
        ok = 'alive' if age < 3 * dm['period'] + 120 else 'DOWN?'
        out[0] += f': daemon {ok} (job {dm["job"]} on {dm["host"].split(".")[0]}, last cycle {age / 60:.0f} min ago)'
    if s:
        nxt = f', {s["next"][1]} from {dt.datetime.fromtimestamp(s["next"][0]):%a %H:%M}' if s.get('next') else ''
        out.append(f'window {s["window"]}{nxt}')
        out.append('submit budget: ' + ', '.join(
            f'{q} {v["total"]}/{v["limit"] or "-"} (hand {v["hand"]})' for q, v in sorted(s['qos'].items())))
        units = s.get('units', {})
        out.append('running caps (jm jobs): ' + ', '.join(
            f'{c} {v["running"]:g}/{v["cap"] if v["cap"] is not None else "-"} {units.get(c, "jobs")} '
            f'(pending {v["pending"]:g}, held {v["held"]:g})' for c, v in s['classes'].items()))
        lanes = [f'{c} {v["lane"]:g}/{v["lane_cap"]:g}' for c, v in s['classes'].items() if v.get('lane_cap')]
        if lanes:
            out.append('test lane: ' + ', '.join(lanes) + '; approved: ' + (', '.join(
                f'{a["what"]} until {dt.datetime.fromtimestamp(a["until"]):%a %H:%M}' for a in s['approvals']) or 'none'))
        if s.get('requests'):
            out.append('waiting for approval (jm approve ID): ' + ', '.join(f'{r["id"]} {r["name"]}' for r in s['requests']))
        if s.get('partitions'):
            out.append('partitions (all users; mine = my running jobs):')
            for p, u in sorted(s['partitions'].items()):
                pct = lambda a, b: f'{100 * a / b:.0f}%' if b else '-'
                line = (f'  {p:<12} {u["nodes"]} nodes: {u["full"]} full, {u["mixed"]} mixed, {u["idle"]} idle'
                        + (f', {u["other"]} down/drain/resv' if u['other'] else '')
                        + f' | CPU {u["cpus_used"]}/{u["cpus"]} {pct(u["cpus_used"], u["cpus"])}'
                        + (f' | GPU {u["gpus_used"]}/{u["gpus"]}' if u['gpus'] else '')
                        + f' | mem {pct(u["mem_used_gb"], u["mem_gb"])}'
                        + f' | mine: {u["mine_cpus"]} CPU' + (f', {u["mine_gpus"]} GPU' if u['gpus'] else ''))
                out.append(line[:width])
    rows = job_rows(d)
    if rows:
        lines = table(rows, width)
        if height and len(lines) > height - len(out) - 2:
            keep = max(2, height - len(out) - 3)
            lines = lines[:keep] + [f'... {len(lines) - keep} more rows (jm status --all, jm ls -a)']
        out += [''] + lines
    out.append('* = --now or pinned job, c = captured, h = not managed by jm (counts in the submit budget only); '
               'R/P/H = running/pending/held tasks; UNIT/TASK = weight of one task in its cap unit '
               '(nodes: largest of its CPU, memory, GPU shares of a node)')
    return '\n'.join(out)


def cmd_status(argv):
    """jm status [host] [--json] [--all]: this machine's jm, or the one on `host` (over ssh: $JM_REMOTE_CMD, else
    `jm` on the remote PATH, else ~/jobmgr/bin/jm). The table fits the terminal; --all: no row limit."""
    host = next((a for a in argv if not a.startswith('-')), None)
    if host:
        rc = os.environ.get('JM_REMOTE_CMD')
        cmd = f'{rc} status --json' if rc else \
            'if command -v jm >/dev/null; then jm status --json; else ~/jobmgr/bin/jm status --json; fi'
        p = subprocess.run(['ssh', '-o', 'BatchMode=yes', host, 'bash', '-lc', shlex.quote(cmd)],
                           capture_output=True, text=True, timeout=120)
        if p.returncode:
            print(f'jm status {host}: {p.stderr.strip()}', file=sys.stderr); return 1
        d = json.loads(p.stdout)
    else:
        d = status_data()
    if '--json' in argv:
        print(json.dumps(d)); return 0
    size = shutil.get_terminal_size((120, 40))
    print(render(d, size.columns, None if '--all' in argv or not sys.stdout.isatty() else size.lines))
    return 0


COMMANDS = {'submit': cmd_submit, 'ls': cmd_ls, 'status': cmd_status, 'cancel': cmd_cancel, 'prio': cmd_prio,
            'capture': cmd_capture, 'approve': cmd_approve, 'revoke': cmd_revoke,
            'cycle': cmd_cycle, 'daemon': cmd_daemon, 'start': cmd_start, 'stop': cmd_stop}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print('jm ' + '|'.join(COMMANDS) + '   (see README.md)', file=sys.stderr)
        return 2
    return COMMANDS[argv[0]](argv[1:]) or 0
