"""Scheduling decisions of jm, as pure functions of (jm jobs, squeue snapshot, time, config, QOS submit limits).

Two budgets:
  * submit budget, per QOS (Slurm's MaxSubmitPU, array tasks counted): jm feeds its queue only up to
    (1 - hand_room - now_reserve) of it; `jm submit --now` may use up to (1 - hand_room); hand-submitted jobs count.
    At capture_at of the limit, hand-submitted jobs are captured (become jm jobs, top priority) and jm evicts its own
    lowest-priority pending jobs back to its queue until the total is back to (1 - hand_room).
  * running cap, per class (e.g. gpu, cpu) and window (day, night, weekend), counting jm jobs only. A job is started
    only if the cap holds now AND at every later window change before its time limit ends (no overflow at 05:00).
Units: a class counts jobs ("count": "jobs", default), GPUs ("gpus") or node equivalents ("nodes": a job weighs the
largest of its CPU, GPU and memory shares of the class's "node"); every array task counts.
Backfill: the queue is walked in priority order and every job that fits starts, not just the head. A jm job pending in
Slurm for more than stall_after_min (waiting for resources) is "stalled": it stops counting against the cap now, its
group gets no new submission while it waits, and only max_stalled_frac of the cap (at least one job per class) stays
in Slurm as probes; the other stalled jobs go back to the jm queue (retried after stall_backoff_min). So a high
priority group of hard-to-place jobs (4 GPUs each) keeps a probe in the Slurm queue while lower priority groups use the
cap. The cap can be exceeded by at most the probes, if they start. Pending jm jobs that would overflow a later window
(e.g. a 3 h job at 04:30) are held (scontrol hold), or sent back to the queue if stalled, and released when they fit.
Test lane: config test_lane = {class: units} on top of the cap, for short jobs (time limit <= test_max_minutes) you
approved (`jm approve`, until a deadline). A job uses the lane only when it does not fit the cap; it is flagged `lane`
and counts in the lane until it ends. A short job blocked by the cap without approval is listed as a request.
"""
from __future__ import annotations

import datetime as dt
import re
from collections import Counter, defaultdict

INF = float('inf')
RUN = ('RUNNING', 'COMPLETING', 'CONFIGURING', 'SUSPENDED', 'STOPPED')
# pending reasons that do not mean "waiting for resources": not counted (the job cannot start anyway)
IDLE = ('Dependency', 'DependencyNeverSatisfied', 'BeginTime', 'JobArrayTaskLimit', 'JobHeldUser', 'JobHeldAdmin')


def window(t: dt.datetime, night, weekend=None):
    """'weekend', 'night' or 'day'. night = [start hour, end hour]; weekend = [[weekday, hour], [weekday, hour]]
    (Monday = 0), default Friday night start -> Monday night end."""
    s, e = night
    (d0, h0), (d1, h1) = weekend or ((4, s), (0, e))
    x, a, b = t.weekday() * 24 + t.hour, d0 * 24 + h0, d1 * 24 + h1
    if (a <= x < b) if a < b else (x >= a or x < b):
        return 'weekend'
    return 'night' if (t.hour >= s or t.hour < e) else 'day'


def boundaries(now: dt.datetime, night, weekend=None, hours=24 * 14):
    """[(timestamp, window)] of the window changes in the next `hours` (windows change on whole hours)."""
    t, w, out = now.replace(minute=0, second=0, microsecond=0), window(now, night, weekend), []
    for _ in range(hours):
        t += dt.timedelta(hours=1)
        w2 = window(t, night, weekend)
        if w2 != w:
            out.append((t.timestamp(), w2)); w = w2
    return out


class Proj:
    """Projected occupancy of one class: jm units counted now, and units still running at each later window change."""

    def __init__(self, caps, win, bounds):
        self.caps, self.win, self.bounds = caps or {}, win, bounds
        self.now, self.occ = 0.0, [0.0] * len(bounds)

    def cap(self, w):
        return self.caps.get(w, INF)

    def fits(self, units, end, now=True):
        if now and self.now + units > self.cap(self.win) + 1e-9:
            return False
        for (ts, w), o in zip(self.bounds, self.occ):
            if ts >= end:
                break
            if o + units > self.cap(w) + 1e-9:
                return False
        return True

    def add(self, units, end, now=True):
        for i, (ts, _) in enumerate(self.bounds):
            if ts >= end:
                break
            self.occ[i] += units
        if now:
            self.now += units


def by_master(tasks):
    d = defaultdict(list)
    for t in tasks:
        d[t['master']].append(t)
    return d


def classify(partition, cfg):
    for c, d in cfg['classes'].items():
        if partition in d['partitions']:
            return c
    return None


def weight(cls, res, cfg):
    """Units of one job / array task in its class (res: slurm.resources() or a squeue task)."""
    c = cfg['classes'].get(cls, {})
    if c.get('count') == 'gpus':
        return max(1, res['gpus'] * res['nodes'])
    if c.get('count') == 'nodes':
        n = c['node']
        shares = [res['cpus'] / n['cpus'], res['mem_gb'] / n.get('mem_gb', INF), res['gpus'] / n.get('gpus', INF)]
        return round(max(shares[0], res['nodes'] * max(shares[1:])), 3) or 1
    return 1


def prio(j, groups):
    """A job's own priority, else its group's (config `groups`), else its default (capture_prio for captured jobs)."""
    if j.get('prio') is not None:
        return j['prio']
    g = groups.get(j.get('group'), {}).get('prio')
    return j.get('prio_default', 0) if g is None else g


def group_for(name, cmd, cfg):
    """First config group whose `match` regex is found in "<job name> <command>", else None."""
    for g, d in cfg.get('groups', {}).items():
        if d.get('match') and re.search(d['match'], f'{name} {cmd or ""}'):
            return g
    return None


def feed_cap(limit, cfg):
    return INF if limit is None else limit * (1 - cfg['hand_room'] - cfg['now_reserve'])


def now_cap(limit, cfg):
    return INF if limit is None else limit * (1 - cfg['hand_room'])


def deps_state(j, jobs, finished):
    """'ok' (all --after deps done), 'wait' or 'broken' (a dep ended badly)."""
    st = 'ok'
    for d in j.get('after', []):
        s = jobs[d]['state'] if d in jobs else finished.get(d, 'gone')
        if s in ('failed', 'cancelled', 'gone', 'blocked'):
            return 'broken'
        if s != 'done':
            st = 'wait'
    return st


def capture(st, tasks, cfg, limits, now, force=False, match=None, pin=False, holds=False, throttles=None):
    """Adopt hand-submitted jobs (of a known class): those of every QOS at capture_at of its limit, or with force all
    of them (whose name contains `match`, if given). Group = job name, priority capture_prio; pin: counted in the
    caps but never held; holds: take over your holds (jm releases them when they fit); throttles: {slurm id: the
    array's own throttle}, kept as an upper bound. Returns the new jm ids."""
    jm_sids = {j['slurm_id'] for j in st['jobs'].values() if j['state'] == 'slurm'}
    total = Counter(t['qos'] for t in tasks)
    new = []
    for sid, ts in by_master(tasks).items():
        q, L = ts[0]['qos'], limits.get(ts[0]['qos'])
        cls = classify(ts[0]['partition'], cfg)
        if sid in jm_sids or cls is None or ts[0]['name'] == 'jm_daemon' or (match and match not in ts[0]['name']):
            continue
        if not force and (L is None or total[q] < cfg['capture_at'] * L):
            continue
        st['seq'] += 1
        jid = str(st['seq'])
        w = weight(cls, ts[0], cfg)
        st['jobs'][jid] = dict(id=jid, seq=st['seq'], group=group_for(ts[0]['name'], ts[0]['cmd'], cfg) or ts[0]['name'],
                               name=ts[0]['name'], cmd=ts[0]['cmd'], state='slurm',
                               slurm_id=sid, cls=cls, qos=q, n=len(ts), w=w, run_units=len(ts) * w,
                               time=ts[0]['limit'], part=ts[0]['partition'], gpus=ts[0]['gpus'],
                               prio=None, prio_default=cfg['capture_prio'], captured=True, pinned=pin, since=now,
                               submitted=now,
                               held=holds and any(t['reason'] == 'JobHeldUser' for t in ts),
                               user_throttle=(throttles or {}).get(sid))
        new.append(jid)
    return new


def evictable(st, tasks, qos, groups, below=INF):
    """jm jobs of `qos` that are wholly pending in Slurm and can go back to the jm queue: lowest priority first.
    Not: captured jobs without sbatch args (jm cannot resubmit them; adopted ones with args can go), --now jobs (the
    caller holds their Slurm id), pinned jobs."""
    bm = by_master(tasks)
    out = [j for j in st['jobs'].values()
           if j['state'] == 'slurm' and j['qos'] == qos and not j.get('pinned')
           and not (j.get('captured') and not (j.get('args') and j.get('cwd')))
           and not j.get('fixed') and prio(j, groups) < below and bm.get(j['slurm_id'])
           and all(t['state'] == 'PENDING' for t in bm[j['slurm_id']])]
    return sorted(out, key=lambda j: (prio(j, groups), -j['seq']))


def to_evict(st, tasks, cfg, limits, qos, need, below=INF):
    """Smallest prefix of evictable jobs freeing >= need submit slots, or [] if impossible."""
    bm, out, freed = by_master(tasks), [], 0
    for j in evictable(st, tasks, qos, cfg['groups'], below):
        if freed >= need:
            break
        out.append(j); freed += len(bm[j['slurm_id']])
    return out if freed >= need else []


def overflow_evictions(st, tasks, cfg, limits):
    """After a capture: jm jobs to evict so that every QOS is back to (1 - hand_room) of its limit."""
    out = []
    for q, n in Counter(t['qos'] for t in tasks).items():
        L = limits.get(q)
        if L is not None and n >= cfg['capture_at'] * L:
            out += to_evict(st, tasks, cfg, limits, q, n - now_cap(L, cfg)) or evictable(st, tasks, q, cfg['groups'])
    return out


def schedule(st, tasks, now, cfg, limits):
    """[(action, jm id[, value])]: hold / release / requeue / submit, and (throttle, id, n) for arrays, in order.
    An array in Slurm is released in part: its throttle is set to the running tasks plus as many pending tasks as
    fit (never above its own throttle), and its pending tasks are held when none fits (running tasks go on)."""
    nowd = dt.datetime.fromtimestamp(now)
    win, bounds = window(nowd, cfg['night'], cfg['weekend']), boundaries(nowd, cfg['night'], cfg['weekend'])
    proj = {c: Proj(cfg['limits'].get(c), win, bounds) for c in cfg['classes']}
    lane = {c: Proj(dict.fromkeys(('day', 'night', 'weekend'), u), win, bounds) for c, u in cfg.get('test_lane', {}).items()}
    appr = [a for a in st.get('approvals', []) if a['until'] > now]
    groups, jobs, bm = cfg['groups'], st['jobs'], by_master(tasks)
    total = Counter(t['qos'] for t in tasks)
    stall_s = cfg['stall_after_min'] * 60
    cands, stalled_groups = [], set()

    def end_of(minutes):
        return INF if minutes is None else now + minutes * 60

    for j in jobs.values():
        P = proj.get(j.get('cls'))
        if j['state'] == 'slurm' and P is not None:
            w, pend, ts = j.get('w', 1), [], bm.get(j['slurm_id'], [])
            arr = any('_' in t['id'] for t in ts) and not j.get('pinned')
            nrun = 0
            for t in ts:
                if t['state'] in RUN:
                    (j.get('lane') and lane.get(j['cls']) or P).add(w, t['end'] or end_of(t['limit'])); nrun += 1
                elif t['state'] == 'PENDING' and (t['reason'] not in IDLE or (t['reason'] == 'JobHeldUser' and j.get('held'))
                                                  or (arr and t['reason'] == 'JobArrayTaskLimit')):
                    pend.append(t)
            held = bool(pend) and all(t['reason'] == 'JobHeldUser' for t in pend)
            if arr and pend:                             # partial release through the array throttle
                cands.append((j, (w, len(pend), nrun), held, False))
                continue
            stall = bool(pend) and not held and now - j.get('since', now) > stall_s
            if pend and j.get('pinned'):
                P.add(len(pend) * w, end_of(j['time']))      # pinned (capture --pin): counted, never held
            elif pend:
                cands.append((j, len(pend) * w, held, stall))
            if stall:
                stalled_groups.add((j['cls'], j['group']))
        elif j['state'] == 'queued' and j.get('not_before', 0) <= now and deps_state(j, jobs, st['finished']) == 'ok':
            cands.append((j, j['run_units'], None, False))

    cands.sort(key=lambda c: (-prio(c[0], groups), c[0]['state'] != 'slurm', c[0]['seq']))
    acts, nsub, probes = [], 0, Counter()

    def place(j, P, units, end):
        """Count a job in the cap if it fits, else in its class's test lane if approved and short (appends the lane
        flag change). False if neither: a short unapproved job is then a request."""
        L = lane.get(j.get('cls'))
        short = L is not None and j.get('time') is not None and j['time'] <= cfg.get('test_max_minutes', 60)
        ok = any(a['what'] in ('all', j['id'], 'group:' + j['group']) for a in appr)
        where = 'cap' if P.fits(units, end) else 'lane' if short and ok and L.fits(units, end) else None
        if where is None:
            if short and not ok:
                acts.append(('request', j['id']))
            return False
        (L if where == 'lane' else P).add(units, end)
        if (where == 'lane') != bool(j.get('lane')):
            acts.append(('lane', j['id'], where == 'lane'))
        return True
    for j, units, held, stall in cands:
        c, end = j.get('cls'), end_of(j['time'])
        P = proj.get(c) or Proj({}, win, bounds)
        if isinstance(units, tuple):
            w, npend, nrun = units
            lo, hi = 0, npend                            # largest k pending tasks that fit (fits is monotonic)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                lo, hi = (mid, hi) if P.fits(mid * w, end) else (lo, mid - 1)
            if lo == 0:                                  # none fits: hold the pending tasks (running ones go on);
                if not held:                             # a throttle at nrun would let Slurm refill each freed slot
                    acts.append(('hold', j['id']))
                continue
            P.add(lo * w, end)
            target = min(nrun + lo, j.get('user_throttle') or INF)
            if j.get('throttle') != target:
                acts.append(('throttle', j['id'], target))
            if held:
                acts.append(('release', j['id']))
        elif j['state'] == 'slurm' and stall:
            cap = P.cap(win)
            room = probes[c] == 0 or probes[c] + units <= cfg['max_stalled_frac'] * cap
            if j.get('captured') or j.get('fixed') or (room and P.fits(units, end, now=False)):
                P.add(units, end, now=False)                  # a probe: counted only at later window changes
                probes[c] += units
            else:
                acts.append(('requeue', j['id']))
        elif j['state'] == 'slurm':
            if place(j, P, units, end):
                if held:
                    acts.append(('release', j['id']))
            elif not held:
                acts.append(('hold', j['id']))
        else:
            q = j['qos']
            if (c, j['group']) in stalled_groups or nsub >= cfg['submit_per_cycle'] \
                    or total[q] + j['n'] > feed_cap(limits.get(q), cfg):
                continue
            n = len(acts)
            if place(j, P, units, end):
                total[q] += j['n']; nsub += 1
                acts.insert(n, ('submit', j['id']))      # before its lane flag
    return acts


def snapshot(st, tasks, now, cfg, limits, usage=None):
    """What `jm status` shows: budgets per QOS, caps and use per class, job counts per group."""
    nowd = dt.datetime.fromtimestamp(now)
    win, bounds = window(nowd, cfg['night'], cfg['weekend']), boundaries(nowd, cfg['night'], cfg['weekend'])
    jm_sids = {j['slurm_id']: j for j in st['jobs'].values() if j['state'] == 'slurm'}
    qos = defaultdict(lambda: {'total': 0, 'hand': 0})
    cls = {c: {'running': 0, 'pending': 0, 'held': 0, 'cap': cfg['limits'].get(c, {}).get(win),
               'lane': 0, 'lane_cap': cfg.get('test_lane', {}).get(c)} for c in cfg['classes']}
    grp = defaultdict(Counter)
    per_job = defaultdict(lambda: {'running': 0, 'pending': 0, 'held': 0, 'reasons': Counter()})
    hand = {}
    for t in tasks:
        qos[t['qos']]['total'] += 1
        j = jm_sids.get(t['master'])
        k = 'running' if t['state'] in RUN else 'held' if t['reason'] == 'JobHeldUser' else 'pending'
        if j is None:
            qos[t['qos']]['hand'] += 1
            h = hand.setdefault(t['master'], dict(name=t['name'], part=t['partition'], gpus=t['gpus'], limit=t['limit'],
                                                  w=weight(classify(t['partition'], cfg), t, cfg)
                                                  if classify(t['partition'], cfg) else None,
                                                  running=0, pending=0, held=0, reasons=Counter()))
            h[k] += 1
            if k == 'pending':
                h['reasons'][t['reason']] += 1
            continue
        grp[j['group']][k] += 1
        per_job[j['id']][k] += 1
        if k == 'pending':
            per_job[j['id']]['reasons'][t['reason']] += 1
        if j.get('cls') in cls:
            cls[j['cls']]['lane' if j.get('lane') and k != 'held' else k] += j.get('w', 1)
    for j in st['jobs'].values():
        if j['state'] != 'slurm':
            grp[j['group']][j['state']] += j.get('n', 1)
    parts = {p: dict(u, mine_cpus=0, mine_gpus=0, mine_mem_gb=0.0) for p, u in (usage or {}).items()}
    for t in tasks:
        if t['state'] in RUN and t['partition'] in parts:
            m = parts[t['partition']]
            m['mine_cpus'] += t['cpus']; m['mine_gpus'] += t['gpus'] * t['nodes']; m['mine_mem_gb'] += t['mem_gb'] * t['nodes']
    for q, d in qos.items():
        d['limit'] = limits.get(q)
    for v in cls.values():
        for k in ('running', 'pending', 'held', 'lane'):
            v[k] = round(v[k], 2)
    return dict(time=now, window=win, approvals=[a for a in st.get('approvals', []) if a['until'] > now],
                requests=[dict(id=i, name=st['jobs'][i]['name']) for i in st.get('requests', []) if i in st['jobs']], next=bounds[0] if bounds else None, qos=dict(qos), classes=cls, partitions=parts,
                units={c: d.get('count', 'jobs') for c, d in cfg['classes'].items()},
                groups={g: dict(c) for g, c in grp.items()},
                hand={i: dict(h, reasons=None, reason=h['reasons'].most_common(1)[0][0] if h['reasons'] else '')
                      for i, h in hand.items()},
                jobs={i: dict(running=v['running'], pending=v['pending'], held=v['held'],
                              reason=v['reasons'].most_common(1)[0][0] if v['reasons'] else '')
                      for i, v in per_job.items()},
                group_prio={g: max(prio(j, cfg['groups']) for j in st['jobs'].values() if j['group'] == g) for g in grp})
