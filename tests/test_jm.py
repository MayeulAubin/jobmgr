import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jm import sched, slurm  # noqa: E402

CFG = {'night': [20, 5], 'weekend': [[5, 0], [0, 5]], 'limits': {'gpu': {'day': 4, 'night': 12, 'weekend': 12}},
       'classes': {'gpu': {'partitions': ['gpu_v100'], 'qos': 'gpu', 'count': 'gpus'}, 'htc': {'partitions': ['htc'], 'qos': 'normal'}},
       'hand_room': 0.1, 'now_reserve': 0.05, 'capture_at': 0.99, 'capture_prio': 1000, 'stall_after_min': 20,
       'max_stalled_frac': 0.25, 'submit_per_cycle': 50, 'groups': {}}
WED = dt.datetime(2026, 12, 9)          # a Wednesday


def ts(day, h, m=0):
    return (WED + dt.timedelta(days=day, hours=h, minutes=m)).timestamp()


def job(i, state='queued', cls='gpu', time=60, prio=0, n=1, sid=None, w=1, **kw):
    return dict(id=str(i), seq=i, group=kw.pop('group', 'g'), name=f'j{i}', state=state, slurm_id=sid, cls=cls,
                qos='gpu' if cls == 'gpu' else 'normal', n=n, w=w, run_units=n * w, time=time, prio=prio, **kw)


def task(sid, state='PENDING', reason='Priority', qos='gpu', part='gpu_v100', end=None, k=None):
    return dict(id=sid if k is None else f'{sid}_{k}', master=sid, name='x', partition=part, qos=qos, state=state,
                reason=reason, limit=60, end=end, gpus=1, cpus=1, mem_gb=1, nodes=1, cmd='')


def st_of(*jobs):
    return {'seq': 100, 'jobs': {j['id']: j for j in jobs}, 'groups': {}, 'finished': {}}


class Table(unittest.TestCase):
    def test_fills_width(self):
        from jm import cli
        row = {k: 'x' for k, *_ in cli.COLS} | {'name': 'n' * 80, 'part': 'p' * 30, 'info': 'i' * 40}
        for width in (60, 90, 130, 200):
            lines = cli.table([row], width)
            self.assertLessEqual(max(map(len, lines)), width)
            self.assertGreaterEqual(len(lines[1]), width - 14, width)   # dropping a column never leaves a wide gap
        self.assertIn('PARTITION', cli.table([row], 200)[0])

    def test_sbatch_needs_job_id(self):
        from unittest import mock
        from jm import cli
        out = subprocess.CompletedProcess([], 0, 'Usage: sbatch [OPTIONS(0)...]\n', '')
        with mock.patch.object(slurm, 'run', return_value=out):
            self.assertRaises(slurm.SlurmError, cli.sbatch, dict(args=['--help'], cwd='.'))
        with mock.patch.object(slurm, 'run', return_value=subprocess.CompletedProcess([], 0, '123;cca\n', '')):
            self.assertEqual(cli.sbatch(dict(args=['s.sh'], cwd='.')), '123')


class Parsing(unittest.TestCase):
    def test_time(self):
        self.assertEqual(slurm.parse_time('90'), 90)
        self.assertEqual(slurm.parse_time('4:00:00'), 240)
        self.assertEqual(slurm.parse_time('1:30'), 2)
        self.assertEqual(slurm.parse_time('3-00:00:00'), 3 * 1440)
        self.assertEqual(slurm.parse_time('1-12'), 2160)
        self.assertIsNone(slurm.parse_time('UNLIMITED'))

    def test_arrays(self):
        self.assertEqual(slurm.array_ids('0-9:2,15%4'), [0, 2, 4, 6, 8, 15])
        self.assertEqual(slurm.split_array('0-4,7%2', 3), ['0-2%2', '3-4,7%2'])
        self.assertEqual(slurm.with_array(['-a', '0-9', '-p', 'htc', 's.sh', 'x'], '3-4'),
                         ['-p', 'htc', '--array=3-4', 's.sh', 'x'])

    def test_gpus(self):
        self.assertEqual([slurm.gpus({'tres': x}) for x in ('gres/gpu:4', 'gres:gpu:v100:2', 'N/A', 'gpu:h100')],
                         [4, 2, 0, 1])
        self.assertEqual([slurm.gpus(x) for x in ({'gres': 'gpu:3'}, {'gpus': 'v100:2'}, {'mem': '4G'})], [3, 2, 0])

    def test_squeue_parse(self):
        """A started array task is listed under its array (%F), not its own job id."""
        out = ('66562797_47|66562797|tl|gpu_v100|gpu|PENDING|JobArrayTaskLimit|4:00:00|N/A|gres/gpu:1|5|20G|1|/x\n'
               '66562797_46|66562797|tl|gpu_v100|gpu|RUNNING|None|4:00:00|2026-12-10T15:00:00|gres/gpu:1|5|20G|1|/x\n'
               '66579156|N/A|sh|gpu_v100|gpu|PENDING|Dependency|3:00:00|N/A|gres/gpu:1|5|50G|1|/a|b\n')
        orig = slurm.run
        slurm.run = lambda *a, **k: type('P', (), {'stdout': out})()
        try:
            t = slurm.squeue('me')
        finally:
            slurm.run = orig
        self.assertEqual([x['master'] for x in t], ['66562797', '66562797', '66579156'])
        self.assertEqual((t[1]['gpus'], t[1]['cpus'], t[1]['mem_gb'], t[2]['cmd']), (1, 5, 20.0, '/a|b'))

    def test_partition_usage(self):
        out = ('n1  gpu_v100  20/4/0/24  180224  191000  gpu:v100:4(S:0-1)  gpu:v100:3(IDX:0-2)  mix\n'
               'n2  gpu_v100  24/0/0/24  191000  191000  gpu:v100:4(S:0-1)  gpu:v100:4(IDX:0-3)  alloc\n'
               'n3  gpu_v100  0/0/24/24  0       191000  gpu:v100:4(S:0-1)  gpu:v100:0(IDX:N/A)  drain*\n'
               'n4  htc*      0/64/0/64  0       192000  (null)             gpu:0                idle\n')
        u = slurm.parse_usage(out)
        g = u['gpu_v100']
        self.assertEqual((g['nodes'], g['full'], g['mixed'], g['other'], g['cpus_used'], g['cpus'], g['gpus_used'],
                          g['gpus']), (3, 1, 1, 1, 44, 48, 7, 8))
        self.assertEqual((u['htc']['idle'], u['htc']['gpus'], u['htc']['cpus']), (1, 0, 64))

    def test_node_units(self):
        res = slurm.resources({'cpus-per-task': '5', 'mem': '50G', 'gres': 'gpu:1'})
        self.assertEqual(res, dict(cpus=5, gpus=1, mem_gb=50.0, nodes=1))
        self.assertEqual(slurm.resources({'ntasks': '2', 'cpus-per-task': '4', 'mem-per-cpu': '2000M'})['mem_gb'], 15.625)
        cfg = {'classes': {'gpu': {'count': 'nodes', 'node': {'cpus': 20, 'gpus': 4, 'mem_gb': 190}},
                           'cpu': {'count': 'nodes', 'node': {'cpus': 64, 'mem_gb': 192}}}}
        self.assertEqual(sched.weight('gpu', res, cfg), 0.263)                        # memory share wins
        self.assertEqual(sched.weight('cpu', dict(cpus=4, gpus=0, mem_gb=38, nodes=1), cfg), 0.198)
        self.assertEqual(sched.weight('cpu', dict(cpus=64, gpus=0, mem_gb=4, nodes=2), cfg), 1.0)

    def test_spec(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, 's.sh').write_text('#!/bin/bash\n#SBATCH -p gpu_v100  # comment\n#SBATCH --time=2:00:00\n'
                                       '#SBATCH -J fromscript\necho hi\n#SBATCH -J ignored\n')
            spec = slurm.job_spec(['-J', 'cli', '--parsable', '-c5', 's.sh', '-t', 'arg'], d)
            self.assertEqual((spec['partition'], spec['time'], spec['job-name']), ('gpu_v100', '2:00:00', 'cli'))


class Windows(unittest.TestCase):
    def test_window(self):
        w = lambda d, h: sched.window(WED + dt.timedelta(days=d, hours=h), [20, 5], [[5, 0], [0, 5]])
        self.assertEqual([w(0, 4), w(0, 5), w(0, 19), w(0, 20)], ['night', 'day', 'day', 'night'])
        self.assertEqual([w(2, 21), w(3, 12), w(5, 4), w(5, 5)], ['night', 'weekend', 'weekend', 'day'])
        # a cluster's windows: day 9-19, night 19-9, weekend Friday 19:00 -> Monday 09:00
        v = lambda d, h: sched.window(WED + dt.timedelta(days=d, hours=h), [19, 9], [[4, 19], [0, 9]])
        self.assertEqual([v(2, 18), v(2, 19), v(5, 8), v(5, 9), v(6, 19), v(0, 8)],
                         ['day', 'weekend', 'weekend', 'day', 'night', 'night'])
        self.assertEqual(sched.window(WED + dt.timedelta(days=2, hours=21), [20, 5]), 'weekend')   # default

    def test_anticipation(self):
        """At 02:00 a 4 h job fits the night cap (12) only if <= 3 others still run past 05:00 (day cap 4)."""
        now = ts(0, 2)
        jobs = [job(i, 'slurm', time=120, sid=str(i)) for i in range(3)]          # end 04:00
        jobs += [job(10 + i, 'slurm', time=600, sid=str(10 + i)) for i in range(3)]  # end 12:00
        tasks = [task(j['slurm_id'], 'RUNNING', end=now + j['time'] * 60) for j in jobs]
        q = [job(20, time=240), job(21, time=240), job(22, time=60)]
        acts = sched.schedule(st_of(*jobs, *q), tasks, now, CFG, {'gpu': 100})
        self.assertEqual(acts, [('submit', '20'), ('submit', '22')])   # 21 would make 5 running at 05:00


class Scheduling(unittest.TestCase):
    def test_backfill_stalled(self):
        """Group A (prio 60, 4 GPUs/job) stalls in Slurm: one A probe stays (25% of the 16-GPU cap), the other stalled
        A jobs go back to the queue, no new A is submitted, and B (prio 50, 1 GPU) fills the cap."""
        now = ts(0, 12)
        cfg = dict(CFG, limits={'gpu': {'day': 16, 'night': 16, 'weekend': 16}})
        a_in = [job(i, 'slurm', sid=str(i), w=4, prio=60, group='A', since=now - 3600) for i in range(4)]
        a_q = [job(10 + i, w=4, prio=60, group='A') for i in range(50)]
        b_q = [job(100 + i, prio=50, group='B') for i in range(30)]
        tasks = [task(str(i), reason='Resources') for i in range(4)]
        acts = sched.schedule(st_of(*a_in, *a_q, *b_q), tasks, now, cfg, {'gpu': 100})
        self.assertEqual([a for a in acts if a[0] == 'requeue'], [('requeue', '1'), ('requeue', '2'), ('requeue', '3')])
        subs = [int(i) for a, i in acts if a == 'submit']
        self.assertEqual(subs, list(range(100, 116)))                 # 16 B jobs, no A

    def test_node_units_schedule(self):
        """Fractional node units: a 2-node day cap takes 7 jobs of 0.263 node (7 x 0.263 = 1.84), not 8."""
        now = ts(0, 12)
        cfg = dict(CFG, classes={'gpu': {'partitions': ['gpu_v100'], 'qos': 'gpu', 'count': 'nodes'}},
                   limits={'gpu': {'day': 2, 'night': 6}})
        run = job(1, 'slurm', sid='1', w=0.263)
        q = [job(10 + i, w=0.263, time=30) for i in range(10)]
        acts = sched.schedule(st_of(run, *q), [task('1', 'RUNNING', end=now + 600)], now, cfg, {'gpu': 100})
        self.assertEqual(len(acts), 6)

    def test_fresh_pending_counts(self):
        """Not stalled yet: a freshly submitted A job counts against the cap now."""
        now = ts(0, 12)
        cfg = dict(CFG, limits={'gpu': {'day': 4, 'night': 4, 'weekend': 4}})
        a = job(1, 'slurm', sid='1', w=4, since=now - 60)
        acts = sched.schedule(st_of(a, job(2)), [task('1', reason='Resources')], now, cfg, {'gpu': 100})
        self.assertEqual(acts, [])

    def test_hold_before_day(self):
        """04:30, night cap 12 -> day cap 4: a fresh pending 3 h job beyond the day cap is held, released later."""
        now = ts(0, 4, 30)
        run = [job(i, 'slurm', time=600, sid=str(i)) for i in range(4)]
        pend = job(9, 'slurm', time=180, sid='9', since=now)
        tasks = [task(str(i), 'RUNNING', end=now + 36000) for i in range(4)] + [task('9')]
        self.assertEqual(sched.schedule(st_of(*run, pend), tasks, now, CFG, {'gpu': 100}), [('hold', '9')])
        pend['held'] = True
        tasks[-1]['reason'] = 'JobHeldUser'
        tasks = tasks[-1:]                                    # the 4 running jobs ended
        self.assertEqual(sched.schedule(st_of(pend), tasks, now, CFG, {'gpu': 100}), [('release', '9')])

    def test_test_lane(self):
        """Day cap 4 full, lane of 2 GPUs: approved short jobs (group T) go to the lane, a long approved one does not,
        an unapproved short one is a request; a running lane job counts in the lane, not in the cap."""
        now = ts(0, 12)
        cfg = dict(CFG, test_lane={'gpu': 2}, test_max_minutes=60)
        run = [job(i, 'slurm', sid=str(i), time=600) for i in range(4)]
        tasks = [task(str(i), 'RUNNING', end=now + 36000) for i in range(4)]
        q = [job(10, group='T', time=30), job(11, group='T', time=600), job(12, time=30), job(13, group='T', time=60),
             job(14, group='T', time=30)]
        st = dict(st_of(*run, *q), approvals=[dict(what='group:T', until=now + 3600)])
        self.assertEqual(sched.schedule(st, tasks, now, cfg, {'gpu': 100}),
                         [('submit', '10'), ('lane', '10', True), ('request', '12'), ('submit', '13'), ('lane', '13', True)])
        lane = job(10, 'slurm', sid='10', time=30, group='T', lane=True)
        tasks.append(task('10', 'RUNNING', end=now + 1800))
        st = dict(st_of(*run, lane, *q[1:]), approvals=[dict(what='all', until=now + 3600)])
        self.assertEqual([a for a in sched.schedule(st, tasks, now, cfg, {'gpu': 100}) if a[0] == 'submit'],
                         [('submit', '12')])                    # one lane slot left; 11 too long
        st['approvals'][0]['until'] = now - 1                  # expired: nothing more
        self.assertEqual([a[0] for a in sched.schedule(st, tasks, now, cfg, {'gpu': 100})], ['request'] * 3)
        tasks[:4] = []                                         # cap free again: a lane job pending in Slurm moves back
        pend = job(20, 'slurm', sid='20', time=30, lane=True, since=now)
        self.assertEqual(sched.schedule(st_of(pend), [task('20')], now, cfg, {'gpu': 100}), [('lane', '20', False)])

    def test_priority_and_feed_cap(self):
        now = ts(2, 22)                                       # Friday night: cap 12
        q = [job(i, prio=i % 3, time=30) for i in range(20)]
        acts = sched.schedule(st_of(*q), [], now, CFG, {'gpu': 10})   # feed cap 8.5 tasks -> 8 submits
        self.assertEqual(len(acts), 8)
        self.assertTrue(all(st_of(*q)['jobs'][i]['prio'] == 2 for _, i in acts[:6]))

    def test_dependency(self):
        a, b = job(1, 'slurm', sid='1'), job(2, after=['1'])
        st = st_of(a, b)
        self.assertEqual(sched.schedule(st, [task('1', 'RUNNING', end=ts(0, 13))], ts(0, 12), CFG, {}), [])
        a['state'] = 'done'
        self.assertEqual(sched.schedule(st, [], ts(0, 12), CFG, {}), [('submit', '2')])
        a['state'] = 'failed'
        self.assertEqual(sched.deps_state(b, st['jobs'], {}), 'broken')

    def test_capture_and_evict(self):
        """gpu limit 10: 9 jm pending + 1 hand job = 100% -> capture the hand job, evict lowest prio down to 9."""
        now = ts(0, 12)
        mine = [job(i, 'slurm', sid=str(i), prio=i) for i in range(9)]
        tasks = [task(str(i)) for i in range(9)] + [task('h1')]
        st = st_of(*mine)
        new = sched.capture(st, tasks, CFG, {'gpu': 10}, now)
        self.assertEqual([st['jobs'][i]['slurm_id'] for i in new], ['h1'])
        self.assertEqual(st['jobs'][new[0]]['group'], 'x')                # group = job name
        self.assertEqual(sched.prio(st['jobs'][new[0]], {}), 1000)                 # no group priority: capture_prio
        self.assertEqual(sched.prio(st['jobs'][new[0]], {'x': {'prio': 80}}), 80)  # the group's wins
        ev = sched.overflow_evictions(st, tasks, CFG, {'gpu': 10})
        self.assertEqual([j['id'] for j in ev], ['0'])        # 10 -> 9 = (1 - hand_room) * 10


    def test_evict_adopted(self):
        """A --now job may evict a captured job only if jm can resubmit it (adopted with sbatch args and cwd)."""
        bare = job(1, 'slurm', sid='1', captured=True, prio=1)
        adopted = job(2, 'slurm', sid='2', captured=True, prio=1, args=['x.sbatch'], cwd='/tmp')
        st, tasks = st_of(bare, adopted), [task('1'), task('2')]
        self.assertEqual([j['id'] for j in sched.evictable(st, tasks, 'gpu', {}, below=85)], ['2'])
        self.assertEqual(sched.evictable(st, tasks, 'gpu', {}, below=1), [])     # never at or above its priority


    def test_capture_all(self):
        """Forced capture adopts every hand job of a known class, below the threshold too; --pin never holds."""
        now = ts(0, 12)
        tasks = [task('h1', 'RUNNING', end=now + 3600), task('h2'), task('h3', part='other')]
        st = st_of()
        self.assertEqual(sched.capture(st, tasks, CFG, {'gpu': 100}, now), [])
        new = sched.capture(st, tasks, CFG, {'gpu': 100}, now, force=True)
        self.assertEqual(sorted(st['jobs'][i]['slurm_id'] for i in new), ['h1', 'h2'])
        cfg = dict(CFG, limits={'gpu': {'day': 1}})
        self.assertEqual(sched.schedule(st, tasks, now, cfg, {'gpu': 100}), [('hold', new[1])])
        st2 = st_of()
        sched.capture(st2, tasks, CFG, {'gpu': 100}, now, force=True, pin=True)
        self.assertEqual(sched.schedule(st2, tasks, now, cfg, {'gpu': 100}), [])


    def test_group_rules(self):
        """Captured jobs join the first group whose regex matches name or command, and follow its priority;
        a --now job (fixed) is held like the others but never evicted."""
        now = ts(0, 12)
        cfg = dict(CFG, groups={'lulo1024': {'prio': 85, 'match': '^lulo1024_|b11g_scola_1024/'},
                                'step': {'prio': 100, 'match': '^fp_hs_step'}},
                   limits={'gpu': {'day': 1}})
        tasks = [dict(task('a'), name='tl_net_02', cmd='/sps/b11g_scola_1024/samples/slurm/net_02.sh'),
                 dict(task('b'), name='fp_hs_stepd2a'), dict(task('c'), name='other')]
        st = st_of()
        new = sched.capture(st, tasks, cfg, {'gpu': 100}, now, force=True)
        js = [st['jobs'][i] for i in new]
        self.assertEqual([j['group'] for j in js], ['lulo1024', 'step', 'other'])
        self.assertEqual([sched.prio(j, cfg['groups']) for j in js], [85, 100, 1000])
        acts = sched.schedule(st, tasks, now, cfg, {'gpu': 100})
        self.assertEqual(sorted(a for a, _ in acts), ['hold', 'hold'])          # cap 1: the 1000 one fits
        f = job(9, 'slurm', sid='9', fixed=True, since=now)
        self.assertEqual(sched.evictable(st_of(f), [task('9')], 'gpu', {}), [])

    def test_array_partial_release(self):
        """A captured held array of 10 tasks (0.25 node each) with a 2-node cap: throttle 8, then release; its own
        throttle (%3) stays an upper bound."""
        now = ts(0, 12)
        cfg = dict(CFG, classes={'gpu': {'partitions': ['gpu_v100'], 'qos': 'gpu', 'count': 'nodes',
                                         'node': {'cpus': 20, 'gpus': 4}}}, limits={'gpu': {'day': 2}})
        tasks = [dict(task('a', reason='JobHeldUser', k=i), cpus=5, gpus=1) for i in range(10)]
        st = st_of()
        [jid] = sched.capture(st, tasks, cfg, {'gpu': 100}, now, force=True, holds=True)
        self.assertEqual(sched.schedule(st, tasks, now, cfg, {'gpu': 100}), [('throttle', jid, 8), ('release', jid)])
        st['jobs'][jid].update(held=False, throttle=8)
        for t in tasks[:8]:
            t.update(state='RUNNING', end=now + 3600)
        for t in tasks[8:]:
            t['reason'] = 'JobArrayTaskLimit'
        self.assertEqual(sched.schedule(st, tasks, now, cfg, {'gpu': 100}), [('hold', jid)])   # full: hold the pending tasks, or Slurm refills freed slots
        st['jobs'][jid]['held'] = True
        for t in tasks[8:]:
            t['reason'] = 'JobHeldUser'
        self.assertEqual(sched.schedule(st, tasks, now, cfg, {'gpu': 100}), [])       # held, still full: nothing
        tasks[0]['state'] = 'COMPLETED'
        self.assertEqual(sched.schedule(st, tasks, now, cfg, {'gpu': 100}), [('release', jid)])   # a slot frees: 1 more
        tasks[0]['state'] = 'RUNNING'
        for t in tasks[8:]:
            t['reason'] = 'JobArrayTaskLimit'
        st2 = st_of()
        sched.capture(st2, tasks[8:], cfg, {'gpu': 100}, now, force=True, throttles={'a': 1})
        self.assertEqual(sched.schedule(st2, tasks[8:], now, cfg, {'gpu': 100})[0][2], 1)
        # without --holds, a job you held stays held
        st3 = st_of()
        held = [dict(t, reason='JobHeldUser', state='PENDING') for t in tasks]
        sched.capture(st3, held, cfg, {'gpu': 100}, now, force=True)
        self.assertEqual(sched.schedule(st3, held, now, cfg, {'gpu': 100}), [])

    def test_eviction_crash_recovery(self):
        """A job saved as 'evicting' and then gone from Slurm goes back to the queue, not to 'cancelled'."""
        from jm import cli
        j = job(1, 'slurm', sid='77', evicting=True, args=['x.sh'])
        st = st_of(j)
        orig = slurm.sacct_states
        slurm.sacct_states = lambda ids: {'77': ['CANCELLED']}
        try:
            cli.reconcile(st, [], ts(0, 12))
        finally:
            slurm.sacct_states = orig
        self.assertEqual((j['state'], j['slurm_id']), ('queued', None))


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        b = self.d / 'bin'; b.mkdir()
        for c in ('sbatch', 'squeue', 'scontrol', 'scancel', 'sacct', 'sacctmgr', 'mail'):
            (b / c).symlink_to(ROOT / 'tests' / 'fakeslurm.py')
        (self.d / 'job.sh').write_text('#!/bin/bash\n#SBATCH -p gpu_v100\n#SBATCH -t 30\necho\n')
        self.env = dict(os.environ, PATH=f'{b}:{os.environ["PATH"]}', JM_HOME=str(self.d / 'jm'),
                        FAKE_SLURM=str(self.d / 'slurm.json'))
        (self.d / 'jm').mkdir()
        (self.d / 'jm' / 'config.json').write_text(json.dumps(
            {'limits': {'gpu': {'day': 3, 'night': 3, 'weekend': 3}}, 'retries': 1,
             'classes': {'gpu': {'partitions': ['gpu_v100'], 'qos': 'gpu', 'count': 'gpus'}}}))

    def jm(self, *a, env=None):
        p = subprocess.run([str(ROOT / 'bin' / 'jm'), *a], capture_output=True, text=True, cwd=self.d,
                           env=dict(self.env, **(env or {})))
        self.assertIn(p.returncode, (0, 75), p.stderr)
        return p

    def slurm(self):
        return json.loads((self.d / 'slurm.json').read_text())

    def test_flow(self):
        ids = self.jm('submit', '-g', 'shA', '--', '--array=0-6', 'job.sh', env={'JM_TEST_X': 'hello'}).stdout.split()
        self.assertEqual(len(ids), 3)                               # array split into chunks of <= cap 3
        self.jm('submit', 'job.sh')
        self.jm('cycle')                                            # cap 3: first chunk (3 tasks) only
        jobs = self.slurm()['jobs']
        self.assertEqual(len(jobs), 1)
        [sid] = jobs
        self.assertEqual(jobs[sid]['env_x'], 'hello')               # submitter's environment kept
        subprocess.run([str(ROOT / 'tests' / 'fakeslurm.py'), 'set', sid, 'FAILED'], env=self.env)
        self.jm('cycle')                                            # failed -> retried (retries 1) -> resubmitted
        self.assertEqual(len(self.slurm()['jobs']), 1)
        self.jm('prio', 'group:shA', '-5')
        sid = next(iter(self.slurm()['jobs']))
        subprocess.run([str(ROOT / 'tests' / 'fakeslurm.py'), 'set', sid, 'COMPLETED'], env=self.env)
        self.jm('cycle')            # shA now below the plain job: job.sh first, then chunk 3 (1 task) backfills
        self.assertEqual(sorted(list(j['tasks']) for j in self.slurm()['jobs'].values()), [['6'], ['None']])
        # --now: gpu limit 10, now cap 9. Fill with hand jobs, then --now evicts queued jm work to fit.
        for _ in range(8):
            subprocess.run(['sbatch', '-p', 'gpu_v100', str(self.d / 'job.sh')], env=self.env, capture_output=True)
        p = self.jm('submit', '--now', '--wait', '1', '--', '--parsable', 'job.sh')
        self.assertTrue(p.stdout.strip().isdigit(), p.stdout + p.stderr)
        self.assertEqual(sum(1 for j in self.slurm()['jobs'].values() if j['qos'] == 'gpu'), 9)
        self.jm('cycle')
        out = self.jm('status').stdout
        self.assertIn('QUEUED', out)
        self.assertIn('RUN', out.replace('PEND', 'RUN'))
        self.assertIn('shA', self.jm('ls').stdout)
        self.assertIn('PENDh', out)                                  # hand jobs listed
        self.assertIn('captured x: ', self.jm('capture').stdout)
        self.assertNotIn('PENDh', self.jm('cycle', '--dry-run').stdout)


if __name__ == '__main__':
    unittest.main()
