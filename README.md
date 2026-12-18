# jobmgr (`jm`): a personal job manager for Slurm

`jm` sits between you and `sbatch`. You hand it jobs; a small daemon (itself a Slurm job) submits them when they fit:

* **priorities and groups**: jobs belong to groups with a default priority; higher priority goes first;
* **submit budget**: stays under your QOS submit limits (`MaxSubmitPU`, every array task counted), keeping room
  for the jobs you submit by hand;
* **running caps per time window**: e.g. 8 CPU nodes by day, 20 at night, no cap at the weekend. A job only starts
  if it will not overflow a later, tighter window before its time limit ends;
* **backfilling**: hard-to-place jobs waiting for resources do not block the queue (see below);
* **watches**: restart long job chains that died, with optional mail;
* **`jm status [host]`**: one table of everything, locally or on a remote cluster over ssh.

Pure Python (3.9+), standard library only, no root, no database: state is a JSON file in `$JM_HOME` (default
`~/.jm`), shared between the login node and the daemon's node (needs a home directory with working `flock`,
e.g. NFSv4).

## Install

```bash
git clone git@github.com:MayeulAubin/jobmgr.git ~/jobmgr && export PATH=~/jobmgr/bin:$PATH   # add to ~/.profile
# or: pip install --user git+https://github.com/MayeulAubin/jobmgr.git
```
Install it on your laptop too if you want `jm status <cluster>` there (it only needs ssh access).

Then write `~/.jm/config.json` (below), check one pass with `jm cycle --dry-run`, and start the daemon: `jm start`
(`jm start --capture` to put the jobs already in your queue under jm too).

## Commands

```
jm submit [-g GROUP] [--prio N] [--after ID,ID] [--retries N] [--] <sbatch args>   # queue: prints jm ids
jm submit --now [--wait SEC] [-g GROUP] [--prio N] [--] <sbatch args>             # submit at once: Slurm id
jm status [HOST] [--all] [--json]      # table sized to the terminal; HOST: over ssh
jm ls [-a] [GROUP]                     # jm jobs (-a: finished ones too)
jm prio ID[,ID..]|group:NAME N         # group:NAME sets the group default
jm cancel ID[,ID..]|group:NAME
jm capture [--pin] [--holds] [--dry-run] [NAME]  # adopt jobs you submitted without jm (see below)
jm approve [all|ID|group:NAME] [--hours H]       # test lane: let these short jobs go over the cap (see below)
jm revoke all|ID|group:NAME
jm start [--capture [--pin]] | jm stop # submit / cancel the daemon (--capture: adopt the existing jobs first)
jm cycle [--dry-run]                   # one scheduling pass by hand (--dry-run: print what it would do)
```

`jm submit` takes the same arguments as `sbatch` (the script's `#SBATCH` lines are read too). A queued job is later
submitted from the same directory and with the same environment as your `jm submit` call.

* **Groups**: `-g`, else the first group of the config whose `match` regex is found in "<job name> <script path>",
  else the job name. Group priorities live in the config (`groups`; `jm prio group:NAME N` writes there). A job's
  own `--prio` wins over its group's.
* **`--now`**: for job chains that need the Slurm id at once (`--parsable` and `--dependency=afterok:<id>` work as
  with sbatch). Needs submit room only; once in Slurm it is held like any jm job when it does not fit the running
  caps, but never sent back to the jm queue (the caller has its id). If the QOS is full, it
  sends lower-priority queued jm jobs back to the jm queue to make room; it only waits when your hand-submitted and
  `--now` jobs fill the budget, and gives up with exit code 75 after `--wait SEC` (0 = wait forever).
* **`--after`**: start after these jm jobs completed successfully; if one fails, the job is blocked.
* **`--retries N`**: requeue after FAILED / TIMEOUT / NODE_FAIL / OUT_OF_MEMORY.
* Arrays bigger than `array_chunk` tasks (or than the class's smallest cap) are split into several jm jobs.

## How jobs are scheduled

**Submit budget** (per QOS, from `sacctmgr` or `submit_limits`; counts jobs, every array task counted, including the
jobs you did not submit through jm): the jm queue is fed up to `1 - hand_room - now_reserve` (85 %) of the limit;
`--now` may go up to `1 - hand_room` (90 %); the rest is for hand submissions. If the total still reaches
`capture_at` (99 %), jm *captures* your hand-submitted jobs (group `captured`, priority `capture_prio`: they are jm
jobs from then on, counted in the caps) and sends its own lowest-priority pending jobs back to its queue until the
QOS is at 90 % again. Jobs you held yourself are never released by jm.

**Capturing existing jobs**: `jm capture` adopts every queued job of yours that jm does not manage yet (on a
partition of a known class; `NAME`: only jobs whose name contains it), grouped by the same rules (group `match`
regexes, here tested on the job name and command), with their group's priority, or `capture_prio` if it has none.
From then on they count in the running caps, and their pending tasks that do not fit are held; with `--pin` they
count but are never held. Jobs you held yourself stay held unless `--holds`: jm then takes the hold over and releases
them when they fit (this replaces any script of yours that holds and releases jobs by the clock). `--dry-run` lists
what would be captured and done. Jobs jm does not manage still appear in
`jm status` (state suffix `h`); they count in the submit budget only. With `"auto_capture": true` the daemon
captures every new job at each cycle, whoever submitted it (scripts calling plain `sbatch` included): jm is then the
only master of your queue.

**Running caps** (`limits`, per class and window, jm jobs only): at every cycle the queue is walked in priority order
and each job that fits is submitted. A job fits if the cap holds now *and* at every later window change before its
time limit ends: at 02:00, a 6 h job does not start if it would still run when the tighter day cap begins. Jobs
already pending in Slurm that no longer fit (e.g. at 08:30) are held, and released when they fit again. An array
in Slurm is released in part: jm sets its throttle (`ArrayTaskThrottle`) to the running tasks plus as many pending
tasks as fit, never above the throttle it was submitted with, so a 1000-task array runs at the cap's pace.

**Units**: a class counts jobs (`"count": "jobs"`, default), GPUs (`"gpus"`) or node equivalents (`"nodes"`): a job
weighs the largest of its CPU, memory and GPU shares of the class's `node`, so with 20-CPU / 4-GPU / 190 GB nodes a
1-GPU, 5-CPU, 50 GB job counts 0.263 node.

**Backfilling**: say group A (priority 60) holds 1000 jobs of 4 GPUs each, hard to place, and group B (priority 50)
100 jobs of 1 GPU. A job pending in Slurm longer than `stall_after_min` is *stalled*: it no longer counts against the
cap now, its group gets no new submissions, and only `max_stalled_frac` of the cap (at least one job per class) stays
in Slurm as probes; the other stalled jobs go back to the jm queue for `stall_backoff_min`. So A keeps a probe in the
Slurm queue while B fills the cap, and A gets the room back as soon as its jobs start. The cap can be exceeded by the
probes, if they start.

**Test lane**: `"test_lane": {"gpu": 1}` gives each listed class that many units on top of its cap, for short jobs
(time limit at most `test_max_minutes`, 60) that you approved with `jm approve` (by default until the next window
change, e.g. tonight 20:00; `--hours H` otherwise). A job goes to the lane only when it does not fit the cap; it then
counts in the lane until it ends. A short job blocked by the cap and not approved is a request: `jm status` lists it
(and it is mailed once if mail is on), so you can approve it while you wait for a test.

## Configuration: `$JM_HOME/config.json`

Re-read at every cycle. Every key is optional (defaults in `jm/cli.py`, `DEFAULTS`). An example, for a cluster with
4-GPU nodes and 64-CPU nodes, capped by day and at night but not at the weekend:

```json
{
  "classes": {
    "gpu": {"partitions": ["gpu"], "qos": "normal", "count": "nodes", "node": {"cpus": 20, "gpus": 4, "mem_gb": 190}},
    "cpu": {"partitions": ["cpu", "cpu_bigmem"], "qos": "normal", "count": "nodes", "node": {"cpus": 64, "mem_gb": 192}}
  },
  "night": [19, 9],
  "weekend": [[4, 19], [0, 9]],
  "limits": {"gpu": {"day": 2, "night": 6}, "cpu": {"day": 8, "night": 20}},
  "groups": {"sims": {"prio": 100, "match": "^sim_"}, "analysis": {"prio": 50, "match": "/projects/survey/analysis/"}},
  "daemon": {"partition": "cpu", "account": "myproject", "time": "7-00:00:00", "max_runtime_h": 160},
  "mail": false
}
```

| key | meaning (default) |
|---|---|
| `classes` | class name -> `partitions` it covers, `qos` used for the budget check before submission, `count`, `node`. Jobs on other partitions are never capped nor captured. |
| `night`, `weekend` | night = [start hour, end hour] (`[20, 7]`); weekend = [[weekday, hour], [weekday, hour]], Monday = 0 (Friday night start -> Monday night end). Windows change on whole hours. |
| `limits` | class -> window (`day`, `night`, `weekend`) -> cap in the class's units; absent = no cap. |
| `groups` | group -> `prio`, `match` (regex searched in "<job name> <command>"; first match wins). |
| `submit_limits` | QOS -> submit limit, overriding `sacctmgr` (useful when the limit is per account or not visible). |
| `hand_room`, `now_reserve`, `capture_at`, `capture_prio`, `auto_capture` | budget fractions and capture (0.10, 0.05, 0.99, 1000, false). |
| `stall_after_min`, `max_stalled_frac`, `stall_backoff_min` | backfilling (20, 0.25, 60). |
| `array_chunk`, `submit_per_cycle`, `default_time_min`, `retries`, `period` | (20, 50, 60, 0, 60 s) |
| `daemon` | `partition`, `qos`, `account`, `time`, `mem` of the daemon job; it resubmits itself (afterany) after `max_runtime_h`. `"login": true`: run it as a detached process on the login node where you type `jm start` instead (for clusters whose compute nodes may not submit jobs); `jm stop` on that node; restart it by hand after a reboot. |
| `mail`, `mail_to`, `daily_hour` | mails off by default; `true` sends restarts, stops, captures, repeated failures and a daily status (to `$USER` via `mail`, or `mail_to`). |
| `test_lane`, `test_max_minutes` | class -> extra units for approved short jobs (none); their time limit (60 min). |
| `watches`, `watch_period` | see below (1800 s). |

### Watches

```json
"watches": [{"name": "run7", "jobs": "/scratch/me/run7/",
             "done": "test -f /scratch/me/run7/COMPLETE", "stop": "cat /scratch/me/run7/STOP",
             "key": "cat /scratch/me/run7/step", "restart": "cd /scratch/me/run7 && ./submit_next.sh",
             "max_restarts": 3}]
```
A watch is alive while one of your queued jobs has `jobs` in its name or command. Every `watch_period`: `done`
exiting 0 = complete (reported once); `stop` exiting 0 = stopped on purpose (its output reported once); seen dead twice
in a row -> `restart`, at most `max_restarts` times per value printed by `key` (the chain's current step). Commands run
with `bash -c` in the daemon's environment; long setups belong in a script.

## Status

`jm status` shows: the daemon's health; the current window; the submit budget per QOS (yours, and how much was
submitted by hand); the running caps (jm jobs, in each class's unit); the use of every partition of your classes by
all users (nodes full / mixed / idle, CPUs, GPUs, memory, from `sinfo`) next to your own running share; then one row
per group, name and state: jm jobs, queued groups and jobs jm does not manage (state suffix `h`). `UNIT/TASK` is the
weight of one task in its class's cap unit (1 for jobs, its GPUs, or its node share).

## Remote status

`jm status cluster.example.org` runs `jm status --json` there over ssh (non-interactive login shell: `jm` must be on
the PATH set in `~/.profile`, or installed in `~/jobmgr`; override with `JM_REMOTE_CMD`) and renders it locally, sized
to your terminal.

## Files in `$JM_HOME`

`config.json` (yours), `state.json` (jobs, groups, test lane approvals, last snapshot), `env/` (environments of queued jobs),
`watch.json`, `history.jsonl` (finished jobs after `keep_done_days`), `daemon_<jobid>.out` (daemon log), `lock`.

Queued jobs live only in `state.json`, written (atomically) after every submission, hold, release, throttle change
and eviction; an eviction is recorded before its `scancel`. Stopping or restarting the daemon loses nothing: the next
one resumes from the file.

## Tests

`python3 -m unittest tests.test_jm`: scheduling as pure functions, plus an end-to-end run against a fake Slurm
(`tests/fakeslurm.py`).
