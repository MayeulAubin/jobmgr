# jm: one shared Slurm job manager

`jm` decides when your jobs on the local cluster may start, across all projects (sCOLA-LULO, Eä visualisation, FoF redo,
ref_12, ...). It holds every pending batch job you submit and releases them highest priority first, within the node
budget. Priorities belong to jobs, not projects, so one LULO job can go before a FoF job and another one after it.
Running jobs are never cancelled.

## Budget

A **node equivalent (eq)** is 1 GPU for a GPU job, or else 128 CPU cores. Fractions add up, so a 32-core job is 0.25 eq.

| when | budget |
|---|---|
| office hours (Mon–Fri 08:30–19:30) | 3 eq, plus a **test lane** of 2 eq for short jobs (time limit ≤ 60 min) that you approve |
| outside office hours | 6 eq; 9 if cluster usage < 75 %; 12 if < 50 % |

* Cluster usage = allocated CPUs / (allocated + free CPUs). Draining nodes count only with their busy cores (their
  idle cores are not available); down or rebooting nodes are left out.
* `protect_office_hours`: at night, a job is released only if all jobs still running at the next office start (judged
  by their time limits) fit in the 3-eq office budget. Weekends count as night, from Friday 19:30 to Monday 08:30.
  A project with `stops_by: "HH:MM"` (e.g. the night-only Gadget segments, which checkpoint at 07:00) is judged to end
  at that time if it comes before its time limit; this end is also used for the backfill check.
* Within the budget, jobs are released by priority (see below), ties by submit time.
  A smaller, lower-priority job may fill a gap only if its time limit ends before the first blocked higher-priority job
  could start (EASY backfill), so a 3-node job is not starved by single-node jobs.
* A job waiting on a dependency or a `--begin` time stays held until that wait is over. It is then released
  like any other job.

## Running it

```
~/jobmgr/jm start          # detached daemon on the login node (log: state/jm.log)
~/jobmgr/jm stop           # held jobs stay held
~/jobmgr/jm status [-v]    # budget, per-project load, approval requests, last cycle's decisions
~/jobmgr/jm plan           # dry run: what a cycle would release/hold now
~/jobmgr/jm now            # force a cycle at the next sweep
```

The daemon sweeps the queue every minute (`sweep_seconds`) and holds new pending jobs at once. It runs a full
release/hold cycle every 30 minutes (`interval_minutes`). A cycle also runs straight away when a job ends, a job appears,
the directives change, or office hours begin or end. If the login node reboots, run `jm start` again.

## Priorities

Every job has a priority, a number where higher means sooner. A new job gets a default: the first of these that applies
is used. You or a Claude agent can then change it with `jm prio`.

1. its own value, set with `jm prio` or `jm submit --prio N` (`jobs.priority` in `directives.yaml`)
2. the first `priority_rules` entry whose regexes match it, e.g. a rule for all `b7_loop*` jobs (a subproject)
3. its project's `priority`, if one is set
4. `default_priority` (50)

```
jm list                              # queue sorted by priority, with where each priority comes from
jm prio 3848851 70                   # set one job (an array id sets all its tasks)
jm prio 3848851 3848849 +10          # relative change
jm prio -n '^b7_loop0' 60            # every current job whose name matches
jm prio -n '^b7_loop' 55 --rule      # a rule: also applies to future b7_loop jobs
jm prio --clear 3848851              # back to the default
```

## Directives

Use these commands, or edit `directives.yaml` by hand. The daemon re-reads the file every minute.

```
jm cap fof_redo 2 | jm cap fof_redo none
jm pause ref12 | jm resume ref12
jm approve [ID|PROJECT|all] [--hours H]   # test lane, by default until 19:30 today
jm revoke viz
jm adopt ID...    # hand a job you held yourself to the manager
jm forget ID...   # take a job back: the manager no longer touches it
jm submit [--prio N] <sbatch args>   # sbatch --hold + adopt: the job cannot start before the manager decides
```

Projects are matched by regexes on `name`, `workdir`, `command` or `comment`, in the order listed under `projects`.
A job that matches none of them goes to `other`.

## Holds

* A job that was **already held** when the manager first saw it is a user hold. The manager leaves it alone unless you
  `jm adopt` it or it was submitted with `jm submit`.
* If you `scontrol release` a job yourself, the manager takes it over and decides for it. To get one job running
  sooner, raise its priority with `jm prio ID N` instead.
* Interactive jobs (`srun`/`salloc`) are never held, but they count against the budget once they run.
* Jobs submitted with a plain `sbatch` can start before the next sweep if nodes are free. They then count against the
  budget. Use `jm submit` (or `sbatch --hold` + `jm adopt`) to avoid this.

## Test-lane approval

During office hours, when the 3 eq are full and a short job is waiting, the manager writes a request to
`state/requests.txt` and `state/jm.log`, and lists it in `jm status`. If `notify.command` is set in `directives.yaml`,
for example `mail -s {subject} you@example.org`, it also runs that command with the request as stdin.
Approve the request with `jm approve`.

## Files

`jm.py` holds the code and `directives.yaml` your directives. `state/` holds `state.json` (which jobs are managed or
user-held, plus approval requests), `jm.log`, `last_cycle.txt` and `requests.txt`. `tests/test_policy.py` holds
synthetic checks of the policy.
