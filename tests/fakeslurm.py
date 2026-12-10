#!/usr/bin/env python3
"""Minimal fake of sbatch / squeue / scontrol / scancel / sacct / sacctmgr for tests. State: $FAKE_SLURM (json).
Jobs never start by themselves: tests set states with `fakeslurm.py set <id> <STATE> [reason]`."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
from jm import slurm  # noqa: E402

P = os.environ['FAKE_SLURM']
db = json.load(open(P)) if os.path.exists(P) else {'next': 1000, 'jobs': {}, 'done': {}}
cmd, args = os.path.basename(sys.argv[0]), sys.argv[1:]
if cmd == 'fakeslurm.py':
    cmd, args = args[0], args[1:]
if cmd == 'sbatch':
    spec = slurm.job_spec([a for a in args if a != '--parsable'], os.getcwd())
    jid = str(db['next']); db['next'] += 1
    ids = slurm.array_ids(spec['array']) if spec.get('array') else [None]
    db['jobs'][jid] = dict(name=spec.get('job-name', 'x'), part=spec.get('partition', 'htc'),
                           qos=spec.get('qos') or ('gpu' if spec.get('partition', '').startswith('gpu') else 'normal'),
                           time=spec.get('time', '1:00:00'), tasks={str(i): ['PENDING', 'Priority'] for i in ids},
                           env_x=os.environ.get('JM_TEST_X', ''), gres=f'gres/gpu:{slurm.gpus(spec)}' if slurm.gpus(spec) else 'N/A')
    print(jid)
elif cmd == 'squeue':
    for jid, j in db['jobs'].items():
        for i, (s, r) in j['tasks'].items():
            tid = jid if i == 'None' else f'{jid}_{i}'
            print('|'.join([tid, jid, j['name'], j['part'], j['qos'], s, r if s == 'PENDING' else 'None',
                            j['time'], 'N/A', j.get('gres', 'N/A'), '1', '1G', '1', '/x/' + j['name']]))
elif cmd == 'scontrol' and args[0] == 'update':
    db.setdefault('throttles', {})[args[1].split('=')[1]] = int(args[2].split('=')[1])
elif cmd == 'scontrol':
    for t in db['jobs'][args[1]]['tasks'].values():
        if t[0] == 'PENDING':
            t[1] = 'JobHeldUser' if args[0] == 'hold' else 'Priority'
elif cmd == 'scancel':
    j = db['jobs'].pop(args[0], None)
    if j:
        db['done'][args[0]] = ['CANCELLED']
elif cmd == 'sacct':
    ids = args[args.index('-j') + 1].split(',')
    for i in ids:
        for s in db['done'].get(i, []):
            print(f'{i}|{s}')
elif cmd == 'sacctmgr':
    print('normal|50\ngpu|10\ndaemon|10')
elif cmd == 'set':          # set <id> <STATE> [reason] ; STATE COMPLETED/FAILED ends the job
    j = db['jobs'][args[0]]
    if args[1] in ('COMPLETED', 'FAILED'):
        db['done'][args[0]] = [args[1]] * len(j['tasks']); del db['jobs'][args[0]]
    else:
        for t in j['tasks'].values():
            t[0] = args[1]; t[1] = args[2] if len(args) > 2 else 'None'
elif cmd == 'mail':
    sys.stdin.read()
json.dump(db, open(P, 'w'))
