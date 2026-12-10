"""Scheduling decisions of jm, as pure functions of (jm jobs, squeue snapshot, time, config, QOS submit limits).

Two budgets:
  * submit budget, per QOS (Slurm's MaxSubmitPU, array tasks counted): jm feeds its queue only up to
    (1 - hand_room - now_reserve) of it; `jm submit --now` may use up to (1 - hand_room); hand-submitted jobs count.
    At capture_at of the limit, hand-submitted jobs are captured (become jm jobs, top priority) and jm evicts its own
    lowest-priority pending jobs back to its queue until the total is back to (1 - hand_room).
  * running cap, per class (gpu, htc...) and window (day, night, weekend), counting jm jobs only. A job is started
    only if the cap holds now AND at every later window change before its time limit ends (no overflow at 05:00).
Backfill: the queue is walked in priority order and every job that fits starts, not just the head. A jm job pending in
Slurm for more than stall_after_min stops counting against the cap *now* (so smaller jobs can run beside it), up to
max_stalled_frac of the cap; it still counts at later window changes. Pending jm jobs that do not fit are held
(scontrol hold) and released when they fit again: that is how a long night job is kept from starting at 04:00.
"""
from __future__ import annotations

import bisect
import datetime as dt
from collections import Counter, defaultdict

INF = float('inf')
RUN = ('RUNNING', 'COMPLETING', 'CONFIGURING', 'SUSPENDED', 'STOPPED')
# pending reasons that do not mean "waiting for resources": not counted (the job cannot start anyway)
IDLE = ('Dependency', 'DependencyNeverSatisfied', 'BeginTime', 'JobArrayTaskLimit', 'JobHeldUser', 'JobHeldAdmin')


def window(t: dt.datetime, night):
    """'weekend' (Sat 00:00 -> Mon night end), 'night' (night start -> night end) or 'day'."""
    s, e = night
    if t.weekday() >= 5 or (t.weekday() == 0 and t.hour < e):
        return 'weekend'
    return 'night' if (t.hour >= s or t.hour < e) else 'day'


def boundaries(now: dt.datetime, night, hours=24 * 14):
    """[(timestamp, window)] of the window changes in the next `hours` (windows change on whole hours)."""
    t, w, out = now.replace(minute=0, second=0, microsecond=0), window(now, night), []
    for _ in range(hours):
        t += dt.timedelta(hours=1)
        w2 = window(t, night)
        if w2 != w:
            out.append((t.timestamp(), w2)); w = w2
    return out


class Proj:
    """Projected occupancy of one class: jm units counted now, and units still running at each later window change."""

    def __init__(self, caps, win, bounds):
        self.caps, self.win, self.bounds = caps or {}, win, bounds
        self.ends, self.now = [], 0

    def cap(self, w):
        return self.caps.get(w, INF)

    def fits(self, units, end, now=True):
        if now and self.now + units > self.cap(self.win):
            return False
        for ts, w in self.bounds:
            if ts >= end:
                break
            if len(self.ends) - bisect.bisect_right(self.ends, ts) + units > self.cap(w):
                return False
        return True

    def add(self, units, end, now=True):
        for _ in range(units):
            bisect.insort(self.ends, end)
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


def prio(j, groups):
    if j.get('prio') is not None:
        return j['prio']
    return groups.get(j.get('group'), {}).get('prio', 0)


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


def capture(st, tasks, cfg, limits, now):
    """Adopt hand-submitted jobs of every QOS at capture_at of its limit. Returns the new jm ids."""
    jm_sids = {j['slurm_id'] for j in st['jobs'].values() if j['state'] == 'slurm'}
    total = Counter(t['qos'] for t in tasks)
    new = []
    for sid, ts in by_master(tasks).items():
        q, L = ts[0]['qos'], limits.get(ts[0]['qos'])
        cls = classify(ts[0]['partition'], cfg)
        if sid in jm_sids or cls is None or L is None or total[q] < cfg['capture_at'] * L:
            continue
        st['seq'] += 1
        jid = str(st['seq'])
        st['jobs'][jid] = dict(id=jid, seq=st['seq'], group='captured', name=ts[0]['name'], state='slurm',
                               slurm_id=sid, cls=cls, qos=q, n=len(ts), run_units=len(ts), time=ts[0]['limit'],
                               prio=cfg['capture_prio'], captured=True, since=now, submitted=now)
        new.append(jid)
    return new


def evictable(st, tasks, qos, below=INF):
    """jm jobs of `qos` that are wholly pending in Slurm and can go back to the jm queue: lowest priority first."""
    bm = by_master(tasks)
    out = [j for j in st['jobs'].values()
           if j['state'] == 'slurm' and j['qos'] == qos and not j.get('pinned') and not j.get('captured')
           and prio(j, st['groups']) < below and bm.get(j['slurm_id'])
           and all(t['state'] == 'PENDING' for t in bm[j['slurm_id']])]
    return sorted(out, key=lambda j: (prio(j, st['groups']), -j['seq']))


def to_evict(st, tasks, cfg, limits, qos, need, below=INF):
    """Smallest prefix of evictable jobs freeing >= need submit slots, or [] if impossible."""
    bm, out, freed = by_master(tasks), [], 0
    for j in evictable(st, tasks, qos, below):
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
            out += to_evict(st, tasks, cfg, limits, q, n - now_cap(L, cfg)) or evictable(st, tasks, q)
    return out


def schedule(st, tasks, now, cfg, limits):
    """[(action, jm id)] with action in hold / release / submit, in order."""
    nowd = dt.datetime.fromtimestamp(now)
    night = cfg['night']
    win, bounds = window(nowd, night), boundaries(nowd, night)
    proj = {c: Proj(cfg['limits'].get(c), win, bounds) for c in cfg['classes']}
    groups, jobs, bm = st['groups'], st['jobs'], by_master(tasks)
    total = Counter(t['qos'] for t in tasks)
    stall_s = cfg['stall_after_min'] * 60
    cands = []

    def end_of(minutes):
        return INF if minutes is None else now + minutes * 60

    for j in jobs.values():
        P = proj.get(j.get('cls'))
        if j['state'] == 'slurm' and P is not None:
            pend = []
            for t in bm.get(j['slurm_id'], []):
                if t['state'] in RUN:
                    P.add(1, t['end'] or end_of(t['limit']))
                elif t['state'] == 'PENDING' and (t['reason'] not in IDLE or (t['reason'] == 'JobHeldUser' and j.get('held'))):
                    pend.append(t)
            if pend and j.get('pinned'):
                P.add(len(pend), end_of(j['time']))          # --now jobs: counted, never held
            elif pend:
                cands.append((j, len(pend), all(t['reason'] == 'JobHeldUser' for t in pend)))
        elif j['state'] == 'queued' and deps_state(j, jobs, st['finished']) == 'ok':
            cands.append((j, j['run_units'], None))

    cands.sort(key=lambda c: (-prio(c[0], groups), c[0]['state'] != 'slurm', c[0]['seq']))
    acts, nsub, stalled = [], 0, Counter()
    for j, units, is_held in cands:
        c, end = j.get('cls'), end_of(j['time'])
        P = proj.get(c) or Proj({}, win, bounds)
        if j['state'] == 'slurm':
            max_st = int(cfg['max_stalled_frac'] * P.cap(win)) if P.cap(win) < INF else 0
            stall = (not is_held and now - j.get('since', now) > stall_s and stalled[c] + units <= max_st)
            if P.fits(units, end, now=not stall):
                P.add(units, end, now=not stall)
                stalled[c] += units if stall else 0
                if is_held:
                    acts.append(('release', j['id']))
            elif not is_held:
                acts.append(('hold', j['id']))
        else:
            q = j['qos']
            if nsub >= cfg['submit_per_cycle'] or total[q] + j['n'] > feed_cap(limits.get(q), cfg):
                continue
            if P.fits(units, end):
                P.add(units, end)
                total[q] += j['n']; nsub += 1
                acts.append(('submit', j['id']))
    return acts


def snapshot(st, tasks, now, cfg, limits):
    """What `jm status` shows: budgets per QOS, caps and use per class, job counts per group."""
    nowd = dt.datetime.fromtimestamp(now)
    win, bounds = window(nowd, cfg['night']), boundaries(nowd, cfg['night'])
    jm_sids = {j['slurm_id']: j for j in st['jobs'].values() if j['state'] == 'slurm'}
    qos = defaultdict(lambda: {'total': 0, 'hand': 0})
    cls = {c: {'running': 0, 'pending': 0, 'held': 0, 'cap': cfg['limits'].get(c, {}).get(win)} for c in cfg['classes']}
    grp = defaultdict(Counter)
    for t in tasks:
        qos[t['qos']]['total'] += 1
        j = jm_sids.get(t['master'])
        if j is None:
            qos[t['qos']]['hand'] += 1
            continue
        k = 'running' if t['state'] in RUN else 'held' if t['reason'] == 'JobHeldUser' else 'pending'
        grp[j['group']][k] += 1
        if j.get('cls') in cls:
            cls[j['cls']][k] += 1
    for j in st['jobs'].values():
        if j['state'] != 'slurm':
            grp[j['group']][j['state']] += j.get('n', 1)
    for q, d in qos.items():
        d['limit'] = limits.get(q)
    return dict(time=now, window=win, next=bounds[0] if bounds else None, qos=dict(qos), classes=cls,
                groups={g: dict(c) for g, c in grp.items()},
                group_prio={g: max(prio(j, st['groups']) for j in st['jobs'].values() if j['group'] == g) for g in grp})
