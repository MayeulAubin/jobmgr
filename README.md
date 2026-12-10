# jm: job manager in front of sbatch

One daemon (a `htc_daemon` job) plus a command line tool. It replaces the cca watchdog, the `~/slurm_gate/gpu_sbatch` gate and
the feeder/night-gate daemons. Python 3.9+, stdlib only. State in `$JM_HOME` (default `~/.jm`).

```
jm submit [-g GROUP] [--prio N] [--after ID,ID] [--retries N] [--] <sbatch args>   # queued: prints jm ids
jm submit --now [--wait SEC] [--prio N] [--] <sbatch args>                        # at once: prints the Slurm id
jm ls [-a] [GROUP]          jm prio ID|group:NAME N         jm cancel ID|group:NAME
jm status [HOST] [--json] [--all]   # job table sized to the terminal; HOST: over ssh ($JM_REMOTE_CMD, else
                                    # `jm` on the remote PATH, else ~/jobmgr/bin/jm)
jm start | jm stop          # submit / cancel the daemon;  jm cycle [--dry-run]: one pass by hand
```

## Rules

* **Groups**: a job's group is `-g`, else its job name. `jm prio group:NAME N` sets the group default; a job's own
  `--prio` wins. Higher runs first.
* **Submit budget** (per QOS, Slurm `MaxSubmitPU`, array tasks counted, hand-submitted jobs included): the queue is fed
  up to 85 % (`1 - hand_room - now_reserve`); `--now` may go up to 90 %; the last 10 % is for hand submissions.
* **Capture**: at 99 % of a QOS limit, hand-submitted jobs (of a known class) become jm jobs (group `captured`,
  priority 1000), and jm evicts its own lowest-priority wholly pending queued jobs back to its queue until the QOS
  is at 90 % again. jm never touches jobs held by you (it releases only what it held).
* **`--now`** (chains: tiled_loop, Fisher stage; set `-g` to group them): needs submit room only; never held nor evicted, but counted in the
  running caps. If the QOS is full, it evicts lower-priority queued jm work instead of waiting for the queue to drain;
  it only waits (exit 75 after `--wait`) when hand / captured / `--now` jobs fill everything.
* **Running caps** (`limits`, per class and window, jm jobs only): a job starts only if the cap holds now *and* at
  every later window change before its time limit ends: at 02:00 a 6 h job does not start if it would overflow the
  05:00 day cap. Pending jm jobs that no longer fit (e.g. at 04:30) are held, then released when they fit.
* **Units**: a class counts jobs, or GPUs with `"count": "gpus"` (default for gpu): caps are then in GPUs.
* **Backfill**: the whole queue is scanned in priority order, every job that fits starts. A jm job pending in Slurm
  longer than `stall_after_min` (waiting for resources) is *stalled*: its group gets no new submission, and only
  `max_stalled_frac` of the cap (at least one job per class) stays in Slurm as probes, not counted against the cap
  now; the other stalled jobs go back to the jm queue (resubmittable after `stall_backoff_min`). Example: A (prio 60,
  4 GPUs/job, hard to place) and B (prio 50, 1 GPU): A keeps a probe in the Slurm queue, B fills the cap meanwhile,
  and A gets the room back as soon as its jobs start. The cap can be exceeded by the probes if they start.
* Arrays above `array_chunk` tasks (or above the class's smallest cap) are split into separate jm jobs.
* Queued jobs are submitted with the submitter's environment and working directory, as sbatch would have.
* `--after`: jm-side dependency (after the jm job ended COMPLETED); a failed dependency blocks the job.
* `--retries N`: re-queue after FAILED / TIMEOUT / NODE_FAIL / OUT_OF_MEMORY.

## Config (`$JM_HOME/config.json`, re-read every cycle; defaults in `jm/cli.py:DEFAULTS`)

```json
{
  "limits": {"gpu": {"day": 4, "night": 12, "weekend": 12}, "htc": {"day": 100, "night": 600, "weekend": 600}},
  "night": [20, 5],
  "daemon": {"account": "euclid"},
  "watches": [
    {"name": "1024A", "jobs": "/b11g_scola_1024/samples_tiled/test00_s0_sh0.1/",
     "done": "test -f $RUN/slurm/COMPLETE", "stop": "cat $RUN/slurm/STOP",
     "key": "tail -n 1 $RUN/slurm/jobs.txt | awk '{print $6}'",
     "restart": "cd ~/sCOLA_LULO && source ... && python -m scola_lulo.lulo_b0.tiled_loop $RUN submit"}
  ]
}
```
(`$RUN` stands for the run directory: write it out in each command.)
Classes map partitions to a class and its QOS (`classes`, default gpu = gpu_v100/gpu_h100, htc = htc/htc_highmem);
jobs on other partitions (htc_daemon...) are never capped nor captured. A watch is alive while a queued job's name or
command contains `jobs`; dead twice in a row (`watch_period`) -> `restart`, at most `max_restarts` (3) per `key`.
Mails (opt-in, `"mail": true`): restarts, stops, captures, repeated cycle failures, daily status after
`daily_hour`. Without it the events are only in the daemon log.

The daemon resubmits itself (afterany dependency) before `max_runtime_h`. `jm status` says DOWN? when the last cycle
is older than 3 periods.

Tests: `python3 -m unittest tests.test_jm` (pure scheduling + end to end against `tests/fakeslurm.py`).
