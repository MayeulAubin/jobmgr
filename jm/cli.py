"""jm command line, daemon and watches. State lives in $JM_HOME (default ~/.jm): config.json (yours), state.json
(jobs, groups, last snapshot; written under the lock by the daemon and the commands), env/ (environments of queued
jobs), watch.json, history.jsonl, daemon_<jobid>.out."""
from __future__ import annotations

import datetime as dt
import fcntl
import getpass
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from . import sched, slurm

HOME = Path(os.environ.get('JM_HOME', '~/.jm')).expanduser()
DEFAULTS = {
    'period': 60,                  # s between scheduling cycles
    'night': [20, 5],              # night window hours; weekend = Sat 00:00 -> Mon night end
    'limits': {},                  # running caps of jm jobs: {class: {day: n, night: n, weekend: n}}, absent = no cap
    'classes': {'gpu': {'partitions': ['gpu_v100', 'gpu_h100'], 'qos': 'gpu'},
                'htc': {'partitions': ['htc', 'htc_highmem'], 'qos': 'normal'}},
    'submit_limits': {},           # override of sacctmgr MaxSubmitPU per QOS
    'hand_room': 0.10,             # fraction of each submit limit left to hand-submitted jobs
    'now_reserve': 0.05,           # further fraction kept free from queue feeding for `submit --now`
    'capture_at': 0.99,            # capture hand jobs when a QOS reaches this fraction of its limit
    'capture_prio': 1000,
    'now_prio': 500,               # default priority of `submit --now` jobs (only matters for what they may evict)
    'stall_after_min': 20,
    'max_stalled_frac': 0.25,
    'array_chunk': 20,
    'submit_per_cycle': 50,
    'default_time_min': 60,
    'retries': 0,
    'watch_period': 1800,
    'daily_hour': 8,
    'mail_to': '',
    'keep_done_days': 7,
    'daemon': {'partition': 'htc_daemon', 'qos': 'daemon', 'account': '', 'time': '12-00:00:00', 'mem': '2G',
               'max_runtime_h': 280},
    'watches': [],
}
USER = getpass.getuser()


def config():
    cfg = json.loads(json.dumps(DEFAULTS))
    p = HOME / 'config.json'
    if p.exists():
        cfg.update(json.loads(p.read_text()))
    return cfg


@contextmanager
def locked():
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
    log(f'MAIL: {subject}')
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
    name = spec.get('job-name') or (Path(slurm.split_args(args)[1][0]).name if slurm.split_args(args)[1] else 'wrap')
    t = slurm.parse_time(spec['time']) if spec.get('time') else cfg['default_time_min']
    arrays = [None]
    if spec.get('array'):
        arrays = [spec['array']]
        if chunk:
            caps = [v for v in cfg['limits'].get(cls, {}).values()]
            arrays = slurm.split_array(spec['array'], max(1, min([cfg['array_chunk']] + caps)))
    env = save_env()
    out = []
    for a in arrays:
        st['seq'] += 1
        jid = str(st['seq'])
        n = len(slurm.array_ids(a)) if a else 1
        thr = slurm.array_throttle(a) if a else None
        st['jobs'][jid] = dict(id=jid, seq=st['seq'], group=group or name, name=name, state='queued', slurm_id=None,
                               cls=cls, qos=qos, n=n, run_units=min(n, thr or n), time=t, prio=prio,
                               after=list(after), retries=cfg['retries'] if retries is None else retries,
                               args=list(args), array=a if len(arrays) > 1 else None, cwd=cwd, env=env,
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
        raise slurm.SlurmError(p.stderr.strip()[:500])
    return p.stdout.strip().split(';')[0]


def evict(j):
    slurm.run(['scancel', j['slurm_id']], check=False)
    log(f'evict {j["id"]} ({j["name"]}, slurm {j["slurm_id"]}) back to the queue')
    j.update(state='queued', slurm_id=None, held=False)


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
            j.update(pinned=True, env=None, prio=cfg['now_prio'] if o['prio'] is None else o['prio'])
            q = j['qos']
            used = sum(t['qos'] == q for t in tasks)
            need = used + j['n'] - sched.now_cap(limits.get(q), cfg)
            ev = sched.to_evict(st, tasks, cfg, limits, q, need, below=sched.prio(j, st['groups'])) if need > 0 else []
            if need <= 0 or ev:
                for e in ev:
                    evict(e)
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
        cap = sched.capture(st, tasks, cfg, limits, now)
        if cap:
            names = sorted({st['jobs'][i]['name'] for i in cap})
            notes.append((f'captured {len(cap)} hand-submitted jobs', ' '.join(names)))
            ev = sched.overflow_evictions(st, tasks, cfg, limits)
            for j in ev:
                if dry:
                    log(f'[dry] evict {j["id"]} {j["name"]}')
                else:
                    tasks = [t for t in tasks if t['master'] != j['slurm_id']]
                    evict(j)
        acts = sched.schedule(st, tasks, now, cfg, limits)
        for a, jid in acts:
            j = st['jobs'][jid]
            if dry:
                log(f'[dry] {a} {jid} {j["name"]} ({j["group"]}, {j["n"]} tasks)'); continue
            try:
                if a == 'submit':
                    j.update(state='slurm', slurm_id=sbatch(j), since=time.time(), submitted=time.time(), held=False)
                    log(f'submit {jid} {j["name"]} -> {j["slurm_id"]}')
                else:
                    slurm.run(['scontrol', a, j['slurm_id']])
                    j['held'] = a == 'hold'
                    if a == 'release':
                        j['since'] = time.time()
                    log(f'{a} {jid} {j["name"]} ({j["slurm_id"]})')
            except slurm.SlurmError as e:
                log(f'{a} {jid} failed: {e}')
                j['errors'] = j.get('errors', 0) + 1
                if a == 'submit' and j['errors'] >= 5:
                    j.update(state='failed', ended=now, error=str(e))
                    notes.append((f'job {jid} ({j["name"]}) refused 5 times by sbatch', str(e)))
        st['snap'] = sched.snapshot(st, tasks, now, cfg, limits)
        st['daemon'] = dict(job=os.environ.get('SLURM_JOB_ID'), host=os.uname().nodename, beat=now, period=cfg['period'])
        purge(st, now, cfg)
        if not dry:
            save(st)
    return acts, notes, st['snap']


def sh(cmd, timeout=900):
    p = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)[-4000:]


def run_watches(cfg, tasks):
    """Watchdog of long chains. Each watch: name, jobs (substring of job name or command path: alive if one is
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


def start_daemon(cfg, after=None):
    d = cfg['daemon']
    exe = f'{sys.executable} {Path(sys.argv[0]).resolve()} daemon'
    args = ['sbatch', '--parsable', '-J', 'jm_daemon', '-p', d['partition'], '--qos', d['qos'], '-c', '1',
            '--mem', d['mem'], '-t', d['time'], '-o', str(HOME / 'daemon_%j.out'), f'--export=ALL,JM_HOME={HOME}']
    args += ['-A', d['account']] if d['account'] else []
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
        if time.time() - start > cfg['daemon']['max_runtime_h'] * 3600:
            sid = start_daemon(cfg, after=os.environ.get('SLURM_JOB_ID'))
            log(f'time limit near: successor {sid} submitted, exiting')
            return 0
        time.sleep(cfg['period'])


def cmd_start(argv):
    sq = slurm.run(['squeue', '-u', USER, '-h', '-n', 'jm_daemon', '-o', '%i %T']).stdout.split()
    if sq:
        print(f'jm daemon already queued: {" ".join(sq)}'); return 1
    print(f'jm daemon submitted: {start_daemon(config())}')
    return 0


def cmd_stop(argv):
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
    """jm prio ID[,ID..]|group:NAME N   (group:NAME sets the group default; jobs without their own prio follow it)"""
    with locked():
        st = load()
        if argv[0].startswith('group:'):
            st['groups'].setdefault(argv[0][6:], {})['prio'] = float(argv[1])
        else:
            for j in targets(st, argv[0]):
                j['prio'] = float(argv[1])
        save(st)
    return 0


def cmd_ls(argv):
    """jm ls [-a] [group]   (-a: finished jobs too)"""
    st = load()
    allj = '-a' in argv
    g = [a for a in argv if a != '-a']
    rows = [j for j in st['jobs'].values() if (allj or j['state'] in ('queued', 'slurm')) and (not g or j['group'] == g[0])]
    print(f'{"id":>6} {"group":<16} {"name":<20} {"state":<9} {"slurm":<12} {"prio":>6} {"tasks":>5} {"time":>6}')
    for j in sorted(rows, key=lambda j: (-sched.prio(j, st['groups']), j['seq'])):
        st_ = j['state'] + ('/held' if j.get('held') else '') + ('*' if j.get('pinned') else '')
        print(f'{j["id"]:>6} {j["group"][:16]:<16} {j["name"][:20]:<20} {st_:<9} {j.get("slurm_id") or "-":<12} '
              f'{sched.prio(j, st["groups"]):>6g} {j["n"]:>5} {j["time"] or "inf":>6}')
    return 0


def status_data():
    st = load()
    return dict(home=str(HOME), host=os.uname().nodename, now=time.time(), daemon=st.get('daemon'), snap=st.get('snap'))


def render(d):
    out = [f'jm on {d["host"]} ({d["home"]})']
    dm, s = d.get('daemon'), d.get('snap')
    if not dm:
        out.append('daemon: never ran')
    else:
        age = d['now'] - dm['beat']
        ok = 'alive' if age < 3 * dm['period'] + 120 else 'DOWN?'
        out.append(f'daemon: {ok}, job {dm["job"]} on {dm["host"]}, last cycle {age / 60:.0f} min ago')
    if not s:
        return '\n'.join(out)
    nxt = f', {s["next"][1]} from {dt.datetime.fromtimestamp(s["next"][0]):%a %H:%M}' if s.get('next') else ''
    out.append(f'window: {s["window"]}{nxt}')
    out.append('submit budget (all my jobs / limit, hand-submitted):')
    for q, v in sorted(s['qos'].items()):
        out.append(f'  {q:<10} {v["total"]:>5} / {v["limit"] or "-":<5} hand {v["hand"]}')
    out.append('running caps (jm jobs):')
    for c, v in s['classes'].items():
        out.append(f'  {c:<10} running {v["running"]:>4} / {v["cap"] if v["cap"] is not None else "-":<4} '
                   f'pending {v["pending"]}, held {v["held"]}')
    out.append('groups:')
    for g, v in sorted(s['groups'].items(), key=lambda x: -s['group_prio'].get(x[0], 0)):
        out.append(f'  {g:<20} prio {s["group_prio"].get(g, 0):>5g}  ' + ', '.join(f'{k} {n}' for k, n in sorted(v.items())))
    return '\n'.join(out)


def cmd_status(argv):
    """jm status [host] [--json]: this machine's jm, or the one on `host` (over ssh; JM_REMOTE_CMD, default `jm`)."""
    host = next((a for a in argv if not a.startswith('-')), None)
    if host:
        rc = os.environ.get('JM_REMOTE_CMD', 'jm')
        p = subprocess.run(['ssh', '-o', 'BatchMode=yes', host, f"bash -lc '{rc} status --json'"],
                           capture_output=True, text=True, timeout=120)
        if p.returncode:
            print(f'jm status {host}: {p.stderr.strip()}', file=sys.stderr); return 1
        d = json.loads(p.stdout)
    else:
        d = status_data()
    print(json.dumps(d) if '--json' in argv else render(d))
    return 0


COMMANDS = {'submit': cmd_submit, 'ls': cmd_ls, 'status': cmd_status, 'cancel': cmd_cancel, 'prio': cmd_prio,
            'cycle': cmd_cycle, 'daemon': cmd_daemon, 'start': cmd_start, 'stop': cmd_stop}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print('jm ' + '|'.join(COMMANDS) + '   (see README.md)', file=sys.stderr)
        return 2
    return COMMANDS[argv[0]](argv[1:]) or 0
