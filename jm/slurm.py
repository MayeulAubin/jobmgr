"""Slurm side of jm: sbatch option parsing, array specs, time limits, and thin wrappers around the Slurm commands."""
from __future__ import annotations

import datetime as dt
import os
import shlex
import subprocess

# sbatch options that take no value (everything else takes one, attached with '=' / glued, or as the next token)
NOVAL = {'--parsable', '--hold', '-H', '--exclusive', '--requeue', '--no-requeue', '--test-only', '--quiet', '-Q',
         '--verbose', '-v', '--overcommit', '-O', '--oversubscribe', '-s', '--contiguous', '--spread-job',
         '--use-min-nodes', '--ignore-pbs', '--wait', '-W', '--no-kill', '-k', '--help', '-h', '--usage',
         '--version', '-V'}
SHORT = {'-p': 'partition', '-t': 'time', '-a': 'array', '-J': 'job-name', '-q': 'qos', '-d': 'dependency',
         '-A': 'account', '-o': 'output', '-c': 'cpus-per-task', '-n': 'ntasks', '-N': 'nodes', '-G': 'gpus'}


class SlurmError(RuntimeError):
    pass


def split_args(args):
    """sbatch args -> ([(name, value, tokens)], [script, script args...]). name is the long option name."""
    opts, i = [], 0
    while i < len(args):
        a = args[i]
        if not a.startswith('-') or a == '-':
            return opts, list(args[i:])
        if a.startswith('--'):
            k, eq, v = a[2:].partition('=')
            toks = [a]
            if not eq and a not in NOVAL and i + 1 < len(args):
                v = args[i + 1]; toks.append(v); i += 1
        else:
            k = SHORT.get(a[:2], a[1:2]); toks = [a]
            if len(a) > 2:
                v = a[2:]
            elif a in NOVAL or i + 1 >= len(args):
                v = ''
            else:
                v = args[i + 1]; toks.append(v); i += 1
        opts.append((k, v, toks)); i += 1
    return opts, []


def script_args(path):
    """The #SBATCH options of a batch script (read until its first command line)."""
    out = []
    try:
        with open(path) as f:
            for line in f:
                s = line.strip()
                if s.startswith('#SBATCH'):
                    out += shlex.split(s[7:], comments=True)
                elif s and not s.startswith('#'):
                    break
    except (OSError, UnicodeDecodeError):
        pass
    return out


def job_spec(args, cwd):
    """Effective sbatch options of a submission: #SBATCH lines of the script, overridden by the command line."""
    opts, rest = split_args(args)
    spec = {}
    if rest and not any(k == 'wrap' for k, _, _ in opts):
        spec.update((k, v) for k, v, _ in split_args(script_args(os.path.join(cwd, rest[0])))[0])
    spec.update((k, v) for k, v, _ in opts)
    return spec


def with_array(args, array):
    """args with every --array option replaced by --array=<array> (placed before the script)."""
    opts, rest = split_args(args)
    toks = [t for k, _, ts in opts if k != 'array' for t in ts]
    return toks + [f'--array={array}'] + rest


def parse_time(s):
    """Slurm time limit (M, M:S, H:M:S, D-H, D-H:M, D-H:M:S) -> minutes, rounded up; None if unlimited/unknown."""
    s = (s or '').strip()
    if not s or s.upper() in ('UNLIMITED', 'INFINITE', 'NOT_SET', 'N/A', 'INVALID', 'NONE'):
        return None
    days = 0
    if '-' in s:
        d, s = s.split('-', 1)
        days = int(d)
        p = [int(x) for x in s.split(':')] + [0, 0]
        h, m, sec = p[:3]
    else:
        p = [int(x) for x in s.split(':')]
        h, m, sec = {1: (0, p[0], 0), 2: (0, *p), 3: tuple(p)}[len(p)]
    return days * 1440 + h * 60 + m + (sec + 59) // 60


def array_ids(spec):
    """'0-9:2,15%4' -> [0, 2, 4, 6, 8, 15]"""
    ids = []
    for p in spec.split('%')[0].split(','):
        st = 1
        if ':' in p:
            p, st = p.split(':'); st = int(st)
        if '-' in p:
            a, b = map(int, p.split('-')); ids += range(a, b + 1, st)
        else:
            ids.append(int(p))
    return ids


def array_throttle(spec):
    return int(spec.split('%')[1]) if '%' in spec else None


def compress(ids):
    """[0, 1, 2, 5] -> '0-2,5'"""
    out, i = [], 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        out.append(str(ids[i]) if i == j else f'{ids[i]}-{ids[j]}')
        i = j + 1
    return ','.join(out)


def split_array(spec, chunk):
    """Array spec -> list of sub-specs of at most `chunk` tasks each, throttle kept."""
    ids, t = array_ids(spec), array_throttle(spec)
    sfx = f'%{t}' if t else ''
    return [compress(ids[i:i + chunk]) + sfx for i in range(0, len(ids), chunk)]


def gpus(spec):
    """GPUs per node of a submission ({--gres, --gpus, --gpus-per-node}) or of a squeue %b string ('gres/gpu:v100:2')."""
    for v in (spec.get('gres', ''), spec.get('tres', '')):
        for item in v.split(','):
            if 'gpu' in item:
                last = item.split('gpu', 1)[1].split('(')[0].split(':')[-1]
                return int(last) if last.isdigit() else 1
    for k in ('gpus', 'gpus-per-node'):
        if spec.get(k):
            last = spec[k].split(':')[-1]
            return int(last) if last.isdigit() else 1
    return 0


def mem_gb(s):
    """Slurm memory size ('50G', '4000M', '4000' = MB, '1T') -> GB."""
    s = (s or '').strip().upper().rstrip('B')
    if not s or not s[0].isdigit():
        return 0.0
    unit = s[-1] if s[-1] in 'KMGT' else 'M'
    num = float(s.rstrip('KMGT') or 0)
    return num * {'K': 1 / 1048576, 'M': 1 / 1024, 'G': 1, 'T': 1024}[unit]


def resources(spec):
    """{cpus (total), gpus (per node), mem_gb (per node), nodes} requested by one job / array task."""
    def num(k, d=1):
        v = (spec.get(k) or '').split('-')[0]
        return int(v) if v.isdigit() else d
    cpus = num('cpus-per-task') * num('ntasks')
    mem = mem_gb(spec.get('mem')) or mem_gb(spec.get('mem-per-cpu')) * cpus
    return dict(cpus=cpus, gpus=gpus(spec), mem_gb=round(mem, 3), nodes=num('nodes'))


def parse_ts(s):
    try:
        return dt.datetime.fromisoformat(s).timestamp()
    except (ValueError, TypeError):
        return None


# ---- commands -------------------------------------------------------------------------------------------------------

def run(cmd, env=None, cwd=None, timeout=300, check=True):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=cwd, timeout=timeout)
    if check and p.returncode:
        raise SlurmError(f'{" ".join(cmd[:3])}: exit {p.returncode}: {p.stderr.strip()[-500:]}')
    return p


# %F = array job id (also for started array tasks; %A is their own id on recent Slurm), job id for other jobs
SQ_FMT = '%i|%F|%j|%P|%q|%T|%r|%l|%e|%b|%C|%m|%D|%o'


def squeue(user):
    """One dict per job / array task of `user` (array tasks expanded, as Slurm counts them for the submit limit)."""
    tasks = []
    for line in run(['squeue', '-u', user, '-h', '-r', '-o', SQ_FMT]).stdout.splitlines():
        f = line.split('|', 13)
        if len(f) == 14:
            nodes = int(f[12]) if f[12].isdigit() else 1
            master = f[1] if f[1].isdigit() and f[1] != '0' else f[0].split('_')[0]
            tasks.append(dict(id=f[0], master=master, name=f[2], partition=f[3], qos=f[4], state=f[5], reason=f[6],
                              limit=parse_time(f[7]), end=parse_ts(f[8]), gpus=gpus({'tres': f[9]}),
                              cpus=int(f[10]) if f[10].isdigit() else 1, mem_gb=mem_gb(f[11]), nodes=nodes,
                              cmd=f[13]))
    return tasks


def parse_usage(out):
    """sinfo -N -O NodeHost,Partition,CPUsState,AllocMem,Memory,Gres,GresUsed,StateCompact -> per partition
    {nodes, full, mixed, idle, other, cpus_used, cpus, mem_used_gb, mem_gb, gpus_used, gpus} (all users)."""
    parts = {}
    for line in out.splitlines():
        f = line.split()
        if len(f) < 8:
            continue
        _, part, cs, am, m, gres, gused, state = f[:8]
        part = part.rstrip('*')                   # sinfo marks the default partition
        p = parts.setdefault(part, dict(nodes=0, full=0, mixed=0, idle=0, other=0, cpus_used=0, cpus=0,
                                        mem_used_gb=0.0, mem_gb=0.0, gpus_used=0, gpus=0))
        a, _, o, t = (int(x) if x.isdigit() else 0 for x in cs.split('/'))
        p['nodes'] += 1
        st = state.rstrip('*~#!%$@^-+')
        k = {'alloc': 'full', 'mix': 'mixed', 'idle': 'idle'}.get(st, 'other')
        p[k] += 1
        if k != 'other':                          # drained / down nodes count as unavailable, not as capacity
            p['cpus_used'] += a; p['cpus'] += t - o
            p['mem_used_gb'] += mem_gb(am); p['mem_gb'] += mem_gb(m)
            p['gpus_used'] += gpus({'tres': gused}) if gused not in ('(null)', 'N/A') else 0
            p['gpus'] += gpus({'tres': gres}) if gres not in ('(null)', 'N/A') else 0
    return parts


def partition_usage(partitions):
    fmt = 'NodeHost:60,Partition:60,CPUsState:40,AllocMem:20,Memory:20,Gres:150,GresUsed:150,StateCompact:20'
    try:                                          # display only: never let it break a cycle
        p = run(['sinfo', '-h', '-N', '-p', ','.join(partitions), '-O', fmt], check=False, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return {}
    return parse_usage(p.stdout) if not p.returncode else {}


def array_throttles(user):
    """{array job id: its throttle (the %N of --array)} for the arrays of `user` that have one."""
    out = {}
    for line in run(['squeue', '-u', user, '-h', '-o', '%i']).stdout.split():
        if '%' in line and '_[' in line:
            out[line.split('_')[0]] = int(line.rsplit('%', 1)[1].rstrip(']'))
    return out


def sacct_states(ids):
    """{slurm id: [state of each task]} for finished jobs."""
    out = {}
    ids = list(ids)
    for i in range(0, len(ids), 200):
        p = run(['sacct', '-X', '-n', '-P', '-j', ','.join(ids[i:i + 200]), '-o', 'JobID,State'], check=False)
        for line in p.stdout.splitlines():
            jid, _, state = line.partition('|')
            if state:
                out.setdefault(jid.split('_')[0], []).append(state.split()[0])
    return out


def qos_submit_limits():
    """{qos: MaxSubmitPU} from sacctmgr (qos without a limit are left out)."""
    p = run(['sacctmgr', '-n', '-P', 'show', 'qos', 'format=name,maxsubmitpu'], check=False)
    out = {}
    for line in p.stdout.splitlines():
        q, _, n = line.partition('|')
        if n.strip().isdigit():
            out[q.strip()] = int(n)
    return out
