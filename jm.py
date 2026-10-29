#!/home/aubin/data/.conda_envs/SBMY/bin/python
"""jm — one shared Slurm job manager for all of aubin's projects on the local cluster.

It holds every pending batch job of the user and releases them, highest priority first, as long as the node budget
allows. Each job's priority (higher = sooner) is, first match wins: its own value set with `jm prio` (directives.yaml
`jobs.priority`), the first matching `priority_rules` entry, its project's `priority`, then `default_priority`.
Ties go by submit time. The budget is shared by all jobs (a "node equivalent" = 1 GPU for GPU jobs, else 128 CPU cores; fractions count).

Budget (directives.yaml `limits`, `office`):
  office hours (Mon-Fri 08:30-19:30)  3 node-eq, plus a test lane of 2 node-eq for short jobs (time limit <=
                                      `test_max_minutes`) that the user approved with `jm approve`
  outside office hours                6 node-eq; 9 if cluster usage < 75 %; 12 if < 50 % (usage = allocated /
                                      (allocated + free) CPUs; idle cores of draining nodes are not free)
  protect_office_hours                at night, a job is released only if the jobs still running at the next office
                                      start (by their time limit) fit in the office budget
Running jobs are never cancelled: over budget, the manager just releases nothing.

A full decision cycle runs every `interval_minutes` and also right after a sweep (every `sweep_seconds`) sees a job end,
a new pending job, a directives change or an office-hours boundary. Sweeps hold new pending jobs at once.
Jobs that were already held when first seen (user holds) are left alone unless adopted (`jm adopt`).

Commands: daemon | start | stop | status [-v] | list | plan | now
          | prio ID... N | prio -n REGEX N [--rule] | prio --clear ID...  (N may be relative: +10, -5)
          | cap P N|none | pause P | resume P | approve [ID|PROJECT|all] [--hours H] | revoke WHAT
          | adopt ID... | forget ID... | submit [--prio N] [sbatch args]
"""
import argparse, datetime as dt, fcntl, json, math, os, re, shlex, signal, subprocess, sys, time
from contextlib import contextmanager

import yaml

HOME = os.path.dirname(os.path.abspath(__file__))
DIRECTIVES = f"{HOME}/directives.yaml"
STATE_DIR = f"{HOME}/state"
STATE = f"{STATE_DIR}/state.json"
LOG = f"{STATE_DIR}/jm.log"
PIDFILE = f"{STATE_DIR}/daemon.pid"
LOCK = f"{STATE_DIR}/directives.lock"
TRIGGER = f"{STATE_DIR}/trigger"
LAST = f"{STATE_DIR}/last_cycle.txt"
USER = os.environ.get("USER", "aubin")
BAD_NODE_STATES = re.compile(r"down|fail|maint|boot|reboot|unk|inval|futur", re.I)


# ----------------------------------------------------------------------------------------------- helpers
def now():
    return dt.datetime.now()


def log(msg):
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(f"{now():%Y-%m-%d %H:%M:%S} {msg}\n")


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


@contextmanager
def directives_lock():
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(LOCK, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def load_directives():
    with open(DIRECTIVES) as f:
        return yaml.safe_load(f)


def save_directives(d):
    tmp = DIRECTIVES + ".tmp"
    with open(tmp, "w") as f:
        f.write("# Edited by `jm` commands as well as by hand; the daemon re-reads it every sweep. See README.md.\n")
        yaml.safe_dump(d, f, sort_keys=False, default_flow_style=False, width=120)
    os.replace(tmp, DIRECTIVES)
    open(TRIGGER, "w").close()


def load_state():
    try:
        with open(STATE) as f:
            s = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        s = {}
    for k, v in (("managed", {}), ("testlane", []), ("requests", {}), ("user_held", []), ("seen", [])):
        s.setdefault(k, v)
    return s


def save_state(s):
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(s, f, indent=1)
    os.replace(tmp, STATE)


def hhmm(s):
    if isinstance(s, int):  # YAML 1.1 reads an unquoted 19:30 as sexagesimal minutes
        return dt.time(s // 60, s % 60)
    h, m = str(s).split(":")
    return dt.time(int(h), int(m))


def is_office(t, d):
    o = d["office"]
    if t.isoweekday() not in o["days"] or t.date().isoformat() in [str(x) for x in o.get("holidays") or []]:
        return False
    return hhmm(o["start"]) <= t.time() < hhmm(o["end"])


def next_office_start(t, d):
    o = d["office"]
    for k in range(0, 15):
        day = (t + dt.timedelta(days=k)).date()
        cand = dt.datetime.combine(day, hhmm(o["start"]))
        if cand > t and is_office(cand, d):
            return cand
    return t + dt.timedelta(days=15)


def office_end(t, d):
    return dt.datetime.combine(t.date(), hhmm(d["office"]["end"]))


def num(x):
    if isinstance(x, dict):
        return x.get("number") if x.get("set") and not x.get("infinite") else None
    return x


def tres(s):
    out = {}
    for item in (s or "").split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = v
    return out


def gpus_of(j):
    """GPUs of a job: allocated if running, else requested (per node x nodes, or per job)."""
    for s in (j.get("tres_alloc_str"), j.get("tres_req_str")):
        t = tres(s)
        g = sum(int(re.match(r"\d+", v).group()) for k, v in t.items() if k.startswith("gres/gpu") and ":" not in k
                and re.match(r"\d+", v))
        if g:
            return g
    nn = num(j.get("node_count")) or 1
    for field, mult in (("tres_per_node", nn), ("tres_per_job", 1)):
        m = re.search(r"gpu(?::[A-Za-z0-9_]+)?[:=](\d+)", j.get(field) or "")
        if m:
            return int(m.group(1)) * mult
    return 0


class Job:
    def __init__(self, j):
        aid, tid = num(j.get("array_job_id")), num(j.get("array_task_id"))
        self.id = f"{aid}_{tid}" if aid and tid is not None else str(j["job_id"])
        self.jobid = str(j["job_id"])
        self.array = str(aid) if aid else ""
        self.name = j.get("name", "")
        self.state = (j.get("job_state") or ["?"])[0]
        self.reason = j.get("state_reason", "")
        self.held = bool(j.get("hold")) or self.reason.startswith("JobHeld")
        self.workdir = j.get("current_working_directory", "")
        self.command = j.get("command", "")
        self.comment = j.get("comment", "") or ""
        self.partition = j.get("partition", "")
        self.batch = bool(j.get("batch_flag", True))
        self.limit_min = num(j.get("time_limit")) or 0
        self.start = num(j.get("start_time")) or 0
        self.end = num(j.get("end_time")) or 0
        self.submit = num(j.get("submit_time")) or 0
        self.eligible = num(j.get("eligible_time")) or 0
        self.dependency = j.get("dependency", "") or ""
        self.nodes = j.get("nodes", "")
        self.gpus = gpus_of(j)
        t = tres(j.get("tres_alloc_str") if self.state == "RUNNING" else j.get("tres_req_str"))
        self.cpus = int(t.get("cpu", num(j.get("cpus")) or 1))
        self.nnodes = int(t.get("node", num(j.get("node_count")) or 1))
        self.eq = float(self.gpus) if self.gpus else self.cpus / 128.0
        self.slurm_prio = num(j.get("priority")) or 0  # 0 while held
        # resource kinds it competes for: GPU nodes, CPU nodes (a GPU+CPU heterogeneous job wants both)
        self.kinds = ({"gpu"} if self.gpus else set()) | ({"cpu"} if not self.gpus or self.cpus >= 128 else set())
        self.project = "other"
        self.exempt = False
        self.test = False

    @property
    def active(self):  # occupies resources
        return self.state in ("RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED")

    @property
    def pending(self):
        return self.state == "PENDING"

    def waits_on_dependency_or_begin(self, t):
        return "(unfulfilled)" in self.dependency or (self.eligible and self.eligible > t.timestamp())

    def fields(self):
        return {"name": self.name, "workdir": self.workdir, "command": self.command, "comment": self.comment,
                "partition": self.partition}


def classify(job, d):
    for proj, rules in (d.get("projects") or {}).items():
        rules = rules or {}
        match = rules.get("match") or {}
        if match and any(re.search(rx, job.fields().get(f, "") or "") for f, rx in match.items()):
            job.project = proj
            break
    ex = d.get("exempt") or {}
    job.exempt = (not job.batch and ex.get("interactive", True)) or str(job.id) in map(str, ex.get("jobs") or []) \
        or any(re.search(rx, job.fields().get(f, "") or "") for f, rx in (ex.get("match") or {}).items())
    job.test = job.limit_min <= d.get("test_max_minutes", 60) or job.partition == "testing"


def query_jobs(d):
    r = run(["squeue", "-u", USER, "-r", "--json"])
    if r.returncode != 0:
        raise RuntimeError(f"squeue failed: {r.stderr.strip()}")
    jobs, het = [], {}
    for j in json.loads(r.stdout)["jobs"]:
        job = Job(j)
        if job.state in ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED"):
            leader = num(j.get("het_job_id"))
            if leader:                       # heterogeneous job: one entry under the leader's id, resources summed
                het.setdefault(str(leader), []).append((num(j.get("het_job_offset")) or 0, job))
                continue
            classify(job, d)
            jobs.append(job)
    for leader, comps in het.items():
        comps.sort(key=lambda c: c[0])
        job = comps[0][1]
        job.id = job.jobid = leader          # scontrol hold/release on the leader acts on every component
        for _, c in comps[1:]:
            job.eq += c.eq
            job.cpus += c.cpus
            job.gpus += c.gpus
            job.nnodes += c.nnodes
            job.nodes = ",".join(v for v in (job.nodes, c.nodes) if v)
            job.limit_min = max(job.limit_min, c.limit_min)
            if job.pending and job.start and c.start:
                job.start = max(job.start, c.start)  # it starts when its last component can
        classify(job, d)
        jobs.append(job)
    return jobs


def cluster_usage():
    """Allocated CPUs / (allocated + free CPUs). Draining nodes count only with their busy cores (their idle cores are
    not available), down / rebooting nodes not at all. If sinfo fails, the cluster is taken as full."""
    r = run(["sinfo", "-N", "-h", "-o", "%N|%T|%C"])
    seen, alloc, free = set(), 0, 0
    for line in r.stdout.split():
        node, state, c = line.split("|")
        if node in seen:
            continue
        seen.add(node)
        if BAD_NODE_STATES.search(state):
            continue
        a, i, o, t = map(int, c.split("/"))
        alloc += a
        if not re.search(r"drain|drng", state, re.I):
            free += i
    return alloc / (alloc + free) if r.returncode == 0 and alloc + free else 1.0


# ----------------------------------------------------------------------------------------------- policy
def budget(t, d, usage):
    lim = d["limits"]
    if is_office(t, d):
        return {"regime": "office", "main": lim["office"], "test_extra": lim["office_test_extra"]}
    cap, regime = lim["night"], "night"
    if usage < 0.50:
        cap, regime = lim["night_below_50"], "night<50%"
    elif usage < 0.75:
        cap, regime = lim["night_below_75"], "night<75%"
    return {"regime": regime, "main": cap, "test_extra": 0}


def approved(job, d, t):
    for a in d.get("test_approvals") or []:
        until = a.get("until")
        if until and dt.datetime.fromisoformat(str(until)) < t:
            continue
        what = str(a.get("what"))
        if what in ("all", job.project, job.id, job.jobid):
            return True
    return False


def matches(job, match):
    return bool(match) and any(re.search(rx, job.fields().get(f, "") or "") for f, rx in match.items())


def priority(job, d):
    """(priority, source): explicit per job > first matching rule > project > default."""
    explicit = {str(k): v for k, v in ((d.get("jobs") or {}).get("priority") or {}).items()}
    for k in (job.id, job.jobid, job.array):
        if k and k in explicit:
            return float(explicit[k]), "job"
    for r in d.get("priority_rules") or []:
        if matches(job, r.get("match")) and (not r.get("project") or r["project"] == job.project):
            return float(r["priority"]), "rule " + (r.get("note") or next(iter(r["match"].values())))
    pconf = (d.get("projects") or {}).get(job.project) or {}
    if "priority" in pconf:
        return float(pconf["priority"]), f"project {job.project}"
    return float(d.get("default_priority", 50)), "default"


def sort_key(job, d):
    task = int(job.id.split("_")[1]) if "_" in job.id else 0
    return (-priority(job, d)[0], job.submit, int(job.jobid), task)


EST_MARGIN = dt.timedelta(minutes=10)  # a released job estimated to start sooner than this counts as starting now


def decide(jobs, d, state, t, usage, forecast=None):
    """Return (release ids, hold ids, report lines, approval requests). With a `forecast` dict, also fill it with
    {job id: (expected start, source)}: "run" (started), "slurm" (Slurm's estimate of a released job) or "jm" (when
    the manager expects to release a held job, by playing the held jobs forward in priority order)."""
    b = budget(t, d, usage)
    office = b["regime"] == "office"
    projects = d.get("projects") or {}
    managed = set(state["managed"])
    testlane = set(state["testlane"])

    def stops_by(job, start):  # project `stops_by: "HH:MM"`: its jobs stop themselves at that time (night-only jobs)
        hhmm = (projects.get(job.project) or {}).get("stops_by")
        if not hhmm:
            return None
        h, m = map(int, str(hhmm).split(":"))
        s = start.replace(hour=h, minute=m, second=0, microsecond=0)
        return s if s > start else s + dt.timedelta(days=1)

    # Slurm's estimated starts of released jobs, remembered so that a job held because its estimate did not fit is
    # judged at that estimate again (not from now), instead of flipping between held and released every cycle
    est = {k: v for k, v in (state.get("est") or {}).items() if v > (t + EST_MARGIN).timestamp()}
    for j in jobs:
        if j.pending and not j.held and j.start:
            if j.start > (t + EST_MARGIN).timestamp():
                est[j.id] = j.start
            else:
                est.pop(j.id, None)
    state["est"] = est

    def start_of(job):  # a released job that Slurm has not started yet counts from Slurm's estimated start
        if job.pending and job.id in est:
            return dt.datetime.fromtimestamp(est[job.id])
        return t

    def unscheduled(job):  # released, but Slurm gives no start estimate (outside its backfill planning)
        return job.pending and not job.held and not job.start

    def end_of(job, start=None):  # expected end, by time limit (or the project's stops_by, if earlier)
        if job.active and job.end:
            end = dt.datetime.fromtimestamp(job.end)
            start = dt.datetime.fromtimestamp(job.start) if job.start else t
        else:
            start = start or start_of(job)
            end = start + dt.timedelta(minutes=job.limit_min or 60 * 24 * 7)
        sb = stops_by(job, start)
        return min(end, sb) if sb else end

    # The main budget is a limit on RUNNING jobs over time. `slots` holds (start, end, eq) of running jobs and of the
    # jobs released (or reserved) below; a job fits if the load stays within the budget of the time (office / night,
    # unless protect_office_hours is off) over its whole expected run. Pending jobs (held, or released earlier but
    # not started yet) are all re-decided in priority order, so a released job that no longer fits is held again.
    boundaries = []
    for k in range(-1, 16):
        day = (t + dt.timedelta(days=k)).date()
        for hm in (d["office"]["start"], d["office"]["end"]):
            x = dt.datetime.combine(day, hhmm(hm))
            if x > t:
                boundaries.append(x)

    def cap(x):
        return budget(x, d, usage)["main"] if protect_all else b["main"]

    slots = []

    def load(x, sl=None):
        return sum(q for s0, e0, q in (slots if sl is None else sl) if s0 <= x < e0)

    def conflict(s0, e0, eq, sl=None):  # first time in [s0, e0) where adding eq exceeds the budget, else None
        sl = slots if sl is None else sl
        pts = sorted({s0} | {x for x in boundaries if s0 < x < e0} | {a for a, _, _ in sl if s0 < a < e0})
        for x in pts:
            if load(x, sl) + eq > cap(x) + eps:
                return x
        return None

    eps = 1e-6
    protect_all = d.get("protect_office_hours", True)
    main_used = lane_used = unsched_used = 0.0
    per_proj, per_proj_n = {}, {}
    for j in jobs:
        if not j.active:
            continue
        if j.id in testlane and office:
            lane_used += j.eq
        else:
            main_used += j.eq
            slots.append((t, end_of(j), j.eq))
        per_proj[j.project] = per_proj.get(j.project, 0.0) + j.eq
        per_proj_n[j.project] = per_proj_n.get(j.project, 0) + 1

    candidates = [j for j in jobs if j.pending and j.id in managed and not j.exempt]
    candidates.sort(key=lambda j: sort_key(j, d))
    release, hold, requests, notes = [], [], [], []
    # Slurm, not jm, picks which released job starts first (by its own priority, i.e. age here), so a lower-priority
    # released job could take the nodes a higher-priority released job waits for. `waiting` = released earlier, not
    # started; `fresh` = released in this cycle (no Slurm priority yet: re-judged at a recheck 2 min later).
    waiting, fresh = [], []

    def overtakes(lo, hi):  # could Slurm start `lo` ahead of the waiting `hi`?
        if not lo.kinds & hi.kinds or priority(lo, d)[0] >= priority(hi, d)[0]:
            return False  # other resources, or not lower jm priority: start order does not matter
        if not lo.held and lo.slurm_prio and hi.slurm_prio and lo.slurm_prio < hi.slurm_prio:
            return False  # Slurm already ranks it behind (and backfills it only where it does not delay `hi`)
        if hi.id in est and t + dt.timedelta(minutes=lo.limit_min or 60 * 24 * 7) <= dt.datetime.fromtimestamp(est[hi.id]):
            return False  # ends before `hi`'s planned start
        return True
    reserved, reserved_at = False, {}  # EASY backfill: the first job blocked by the budget gets a reserved slot in the profile
    for j in candidates:
        pconf = projects.get(j.project) or {}
        if j.waits_on_dependency_or_begin(t):
            if not j.held:
                hold.append(j)
            continue
        ok, why, lane = False, "", False
        s0 = start_of(j)
        e0 = end_of(j, s0)
        cap_p = pconf.get("max")
        if pconf.get("paused"):
            why = "project paused"
        elif cap_p is not None and per_proj.get(j.project, 0.0) + j.eq > cap_p + eps:
            why = f"project cap {cap_p}"
        elif pconf.get("max_jobs") is not None and per_proj_n.get(j.project, 0) + 1 > pconf["max_jobs"]:
            why = f"project max_jobs {pconf['max_jobs']}"
        else:
            x = conflict(s0, e0, j.eq)
            if unscheduled(j) and unsched_used + j.eq <= d.get("unscheduled_max", 3) + eps:
                x, s0 = None, None  # not counted until Slurm plans it (or it starts), within `unscheduled_max`
            ahead = next((h for h in waiting if overtakes(j, h)), None)
            if ahead:
                why = f"waits behind released higher-priority {ahead.id} {ahead.name}"
            elif x is None:
                ok = True
            elif office and j.test and x == t and lane_used + j.eq <= b["test_extra"] + eps:
                if approved(j, d, t):
                    ok, lane = True, True
                else:
                    why = "test lane: waiting for approval (jm approve)"
                    requests.append(j)
            else:
                when = "" if x == t else f" at {x:%a %H:%M}"
                why = f"budget full{when} ({load(x):.2f}+{j.eq:.2f} > {cap(x)})"
        if ok:
            if lane:
                lane_used += j.eq
            elif s0 is None:
                unsched_used += j.eq
            else:
                slots.append((s0, e0, j.eq))
                if s0 <= t:
                    main_used += j.eq
            if not lane:
                if any(j.kinds & h.kinds for h in fresh):
                    state["recheck_at"] = (t + dt.timedelta(minutes=2)).timestamp()
                (fresh if j.held else waiting).append(j)
            per_proj[j.project] = per_proj.get(j.project, 0.0) + j.eq
            per_proj_n[j.project] = per_proj_n.get(j.project, 0) + 1
            if j.held:
                release.append((j, lane))
            continue
        if not j.held:
            hold.append(j)
        # first job blocked only by the budget: reserve its earliest fitting slot, so smaller jobs fill around it
        if not reserved and why.startswith("budget full") and j.eq <= max(cap(x) for x in [t] + boundaries) + eps:
            dur = e0 - s0
            # not before the start it is judged at (a held job's remembered Slurm estimate), or the slot is a phantom
            # that blocks smaller jobs while the job itself is never released there
            for x in sorted({s0} | {e for _, e, _ in slots if e > s0} | {y for y in boundaries if y > s0}):
                if conflict(x, x + dur, j.eq) is None:
                    slots.append((x, x + dur, j.eq))
                    reserved_at[j.id] = (x, x + dur)
                    why += f"; reserved {x:%a %H:%M}"
                    reserved = True
                    break
        notes.append((j, why))
    if forecast is not None:
        fill_forecast(forecast, jobs, candidates, release, reserved_at, t, slots, conflict, boundaries, start_of,
                      end_of, est)
    return b, main_used, lane_used, release, hold, notes, requests


def fill_forecast(fc, jobs, candidates, release, reserved_at, t, slots, conflict, boundaries, start_of, end_of, est):
    ends = {}
    for j in jobs:
        if j.active:
            fc[j.id] = (dt.datetime.fromtimestamp(j.start) if j.start else t, "run")
            ends[j.id] = end_of(j)
        elif j.pending and not j.held:  # no estimate now: Slurm's last one, if remembered
            fc[j.id] = ((dt.datetime.fromtimestamp(j.start), "slurm") if j.start else
                        (dt.datetime.fromtimestamp(est[j.id]), "slurm~") if j.id in est else (None, "slurm"))
            ends[j.id] = end_of(j, start_of(j))
    released = {j.id for j, _ in release}
    for j in candidates:
        if j.id in released:
            fc[j.id] = (t, "jm")
            ends[j.id] = end_of(j, t)
    slots = list(slots)
    horizon = t + dt.timedelta(days=15)
    for j in candidates:
        if j.id in fc or not j.held:
            continue
        if j.id in reserved_at:  # its slot is already in the profile
            fc[j.id] = (reserved_at[j.id][0], "jm")
            ends[j.id] = reserved_at[j.id][1]
            continue
        earliest = max(t, dt.datetime.fromtimestamp(j.eligible)) if j.eligible else t
        if j.id in est:
            earliest = max(earliest, dt.datetime.fromtimestamp(est[j.id]))
        parents = re.findall(r"after\w*:(\d+)", j.dependency) if "(unfulfilled)" in j.dependency else []
        if any(p not in ends or ends[p] is None for p in parents):
            fc[j.id] = (None, "jm")
            ends[j.id] = None
            continue
        for p in parents:
            earliest = max(earliest, ends[p])
        dur = end_of(j, t) - t
        found = None
        for x in sorted({earliest} | {e for _, e, _ in slots if e > earliest} | {x for x in boundaries if x > earliest}):
            if x > horizon:
                break
            if conflict(x, x + dur, j.eq, slots) is None:
                found = x
                break
        fc[j.id] = (found, "jm")
        ends[j.id] = found + dur if found else None
        if found:
            slots.append((found, found + dur, j.eq))


# ----------------------------------------------------------------------------------------------- actions
def scontrol(action, ids):
    """Returns {id: error} for the jobs the action failed on."""
    ids, failed = list(ids), {}
    for k in range(0, len(ids), 200):
        r = run(["scontrol", action] + ids[k:k + 200])
        if r.returncode != 0:  # fall back to one by one so a vanished job does not block the others
            for i in ids[k:k + 200]:
                r1 = run(["scontrol", action, i])
                if r1.returncode != 0:
                    failed[i] = r1.stderr.strip()
                    log(f"scontrol {action} {i} failed: {failed[i]}")
    return failed


def notify(d, subject, body):
    log(f"NOTIFY {subject}")
    with open(f"{STATE_DIR}/requests.txt", "a") as f:
        f.write(f"{now():%Y-%m-%d %H:%M} {subject}\n{body}\n\n")
    cmd = (d.get("notify") or {}).get("command")
    if cmd:
        subprocess.run(cmd.format(subject=shlex.quote(subject)), shell=True, input=body, text=True)


def sweep(d, state, t, apply=True):
    """Adopt and hold new pending jobs. Returns (jobs, changed)."""
    jobs = query_jobs(d)
    seen = set(state["seen"])
    managed = state["managed"]
    adopt = {str(x) for x in (d.get("jobs") or {}).get("adopt") or []}
    user_held = set(state["user_held"])
    to_hold, new = [], False
    for j in jobs:
        if j.id not in seen and j.jobid not in seen:
            new = True
        if j.exempt or not j.pending:
            continue
        if j.id in managed:
            continue
        if {j.id, j.jobid, j.array} & adopt or (j.comment.startswith("jm") and j.held):
            managed[j.id] = {"project": j.project, "since": t.isoformat(timespec="seconds")}
            user_held.discard(j.id)
            if apply:
                log(f"adopt {j.id} {j.name} [{j.project}]")
            continue
        if j.held:
            if j.id not in user_held and j.id not in seen:
                user_held.add(j.id)
            continue
        if j.id in user_held:  # the user released it by hand: from now on it is managed again
            user_held.discard(j.id)
        to_hold.append(j)
        managed[j.id] = {"project": j.project, "since": t.isoformat(timespec="seconds")}
    if to_hold and apply:
        scontrol("hold", [j.id for j in to_hold])
        for j in to_hold:
            j.held = True
            log(f"hold new {j.id} {j.name} [{j.project}] {j.eq:.2f} eq")
    for j in to_hold:  # in a dry run, decide as if they had been held
        j.held = True
    live = {j.id for j in jobs}
    for k in list(managed):
        if k not in live:
            del managed[k]
    state["testlane"] = [k for k in state["testlane"] if k in live]
    state["user_held"] = sorted(user_held & live)
    state["seen"] = sorted(live | {j.jobid for j in jobs})
    return jobs, bool(to_hold) or new


def cycle(d, state, t, jobs, apply=True, why=""):
    usage = cluster_usage()
    # jobs we cannot release (e.g. an admin hold) are left out of the budget, so they neither count nor block others
    stuck = state.setdefault("unreleasable", {})
    for k in list(stuck):
        if k not in {j.id for j in jobs}:
            del stuck[k]
    jobs = [j for j in jobs if j.id not in stuck]
    b, main_used, lane_used, release, hold, notes, requests = decide(jobs, d, state, t, usage)
    lines = [f"{t:%Y-%m-%d %H:%M:%S} cycle ({why}) regime={b['regime']} usage={usage:.0%} main={main_used:.2f}/{b['main']}"
             + (f" test-lane={lane_used:.2f}/{b['test_extra']}" if b["test_extra"] else "")]
    if apply:
        if hold:
            scontrol("hold", [j.id for j in hold])
        failed = scontrol("release", [j.id for j, _ in release]) if release else {}
        if failed:
            notify(d, f"jm: {len(failed)} job(s) cannot be released, now ignored",
                   "\n".join(f"  {k}: {e}" for k, e in failed.items())
                   + "\nRelease or cancel them by hand; jm skips them while they stay in the queue.")
            for k, e in failed.items():
                stuck[k] = {"since": t.isoformat(timespec="seconds"), "error": e}
            release = [(j, lane) for j, lane in release if j.id not in failed]
        for j, lane in release:
            if lane:
                state["testlane"].append(j.id)
        for j in hold:
            log(f"hold {j.id} {j.name} [{j.project}]")
        for j, lane in release:
            log(f"release {j.id} {j.name} [{j.project}] {j.eq:.2f} eq" + (" (test lane)" if lane else ""))
        fresh = [j for j in requests if j.id not in state["requests"]]
        if fresh:
            body = "\n".join(f"  {j.id} {j.name} [{j.project}] {j.eq:.2f} eq, {j.limit_min} min" for j in fresh)
            notify(d, f"jm: {len(fresh)} test job(s) wait for test-lane approval",
                   body + "\nApprove with: ~/jobmgr/jm approve <id|project|all> [--hours H]")
            for j in fresh:
                state["requests"][j.id] = t.isoformat(timespec="seconds")
        live = {j.id for j in requests}
        state["requests"] = {k: v for k, v in state["requests"].items() if k in live}
        state["last_cycle"] = t.isoformat(timespec="seconds")
        state["last_regime"] = b["regime"]
        log(lines[0][20:] + f" released {len(release)} held {len(hold)}")
    for j, lane in release:
        lines.append(f"  release {j.id:>12} {j.name:<28} [{j.project}] {j.eq:.2f} eq" + (" test lane" if lane else ""))
    noted = {j.id for j, _ in notes}
    for j in hold:
        if j.id not in noted:
            lines.append(f"  hold    {j.id:>12} {j.name:<28} [{j.project}] (dependency / begin time)")
    for j, why in notes:
        lines.append(f"  wait    {j.id:>12} {j.name:<28} [{j.project}] {j.eq:.2f} eq: {why}")
    return lines


# ----------------------------------------------------------------------------------------------- daemon
def daemon():
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(PIDFILE, "w") as f:
        f.write(str(os.getpid()))
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *a: stop.update(flag=True))
    log(f"daemon started (pid {os.getpid()})")
    last_full, last_active, last_mtime, last_regime = 0.0, None, None, None
    while not stop["flag"]:
        t = now()
        try:
            with directives_lock():
                d = load_directives()
            state = load_state()
            jobs, new = sweep(d, state, t)
            active = {j.id for j in jobs if j.active}
            mtime = max(os.path.getmtime(DIRECTIVES), os.path.getmtime(TRIGGER) if os.path.exists(TRIGGER) else 0)
            regime = "office" if is_office(t, d) else "night"
            reasons = []
            if time.time() - last_full >= 60 * d.get("interval_minutes", 30):
                reasons.append("periodic")
            if last_active is not None and last_active - active:
                reasons.append("job ended")
            if new:
                reasons.append("new job")
            if last_mtime is not None and mtime != last_mtime:
                reasons.append("directives")
            if last_regime is not None and regime != last_regime:
                reasons.append(f"-> {regime}")
            if state.get("recheck_at") and time.time() >= state["recheck_at"]:
                reasons.append("recheck")
                state.pop("recheck_at")
            if reasons:
                lines = cycle(d, state, t, jobs, apply=True, why=", ".join(reasons))
                with open(LAST, "w") as f:
                    f.write("\n".join(lines) + "\n")
                last_full = time.time()
                active = {j.id for j in query_jobs(d) if j.active}
            save_state(state)
            last_active, last_mtime, last_regime = active, mtime, regime
            sleep = d.get("sweep_seconds", 60)
        except Exception as e:  # keep running through slurmctld hiccups
            log(f"error: {type(e).__name__}: {e}")
            sleep = 120
        for _ in range(int(sleep)):
            if stop["flag"]:
                break
            time.sleep(1)
    log("daemon stopped")
    os.remove(PIDFILE)


def daemon_pid():
    try:
        pid = int(open(PIDFILE).read())
        os.kill(pid, 0)
        return pid
    except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError):
        return None


# ----------------------------------------------------------------------------------------------- CLI
def edit(fn):
    with directives_lock():
        d = load_directives()
        fn(d)
        save_directives(d)


def cmd_status(args):
    with directives_lock():
        d = load_directives()
    state = load_state()
    t = now()
    jobs = query_jobs(d)
    pid = daemon_pid()
    usage = cluster_usage()
    b = budget(t, d, usage)
    print(f"daemon: {'running pid %d' % pid if pid else 'NOT RUNNING'}; last cycle {state.get('last_cycle', 'never')}")
    print(f"now {t:%a %H:%M} regime {b['regime']}: budget {b['main']} node-eq"
          + (f" + test lane {b['test_extra']}" if b["test_extra"] else "") + f"; cluster usage {usage:.0%}")
    for p, c in (d.get("projects") or {}).items():
        extra = ", ".join(f"{k}={v}" for k, v in (c or {}).items() if k != "match")
        if extra:
            print(f"  {p}: {extra}")
    by = {}
    for j in jobs:
        s = by.setdefault(j.project, {"run": 0.0, "nrun": 0, "pend": 0, "held": 0, "uheld": 0})
        if j.active:
            s["run"] += j.eq; s["nrun"] += 1
        elif j.id in state["managed"]:
            s["held" if j.held else "pend"] += 1
        else:
            s["uheld"] += 1
    print(f"{'project':<14}{'running':>16}{'released':>10}{'held':>6}{'user-held':>11}")
    tot = 0.0
    for p, s in sorted(by.items()):
        tot += s["run"]
        print(f"{p:<14}{s['nrun']:>6} ({s['run']:5.2f} eq){s['pend']:>10}{s['held']:>6}{s['uheld']:>11}")
    print(f"{'total':<14}{'':>6} ({tot:5.2f} eq)")
    if state["requests"]:
        print("test-lane approval requested for: " + " ".join(state["requests"]) + "   -> jm approve <id|project|all>")
    ap = [a for a in d.get("test_approvals") or [] if not a.get("until") or dt.datetime.fromisoformat(str(a["until"])) > t]
    if ap:
        print("test-lane approvals: " + ", ".join(f"{a['what']} until {a.get('until', '-')}" for a in ap))
    if args.verbose:
        print_list(jobs, d, state)
    if os.path.exists(LAST):
        print("\nlast cycle:\n" + open(LAST).read().rstrip())


def fmt_start(t, x, src):
    if src == "slurm" and x is None:
        return "slurm N/A"
    if x is None:
        return f"{src} ?"
    return f"{src} " + (f"{x:%H:%M}" if x.date() == t.date() else f"{x:%a %d %H:%M}")


def print_list(jobs, d, state):
    t, fc = now(), {}
    try:
        stuck = state.get("unreleasable", {})
        decide([j for j in jobs if j.id not in stuck], d, json.loads(json.dumps(state)), t, cluster_usage(), fc)
    except Exception as e:  # the list must still print
        print(f"  (no start forecast: {e})")
    print(f"  {'state':<6}{'prio':>6} {'job':>12} {'name':<26} {'project':<15}{'eq':>5}{'limit':>7}  {'start':<20}"
          "priority source / nodes")
    for j in sorted(jobs, key=lambda j: (not j.active, sort_key(j, d))):
        tag = "RUN" if j.active else ("held" if j.held else "PD") + ("" if j.id in state["managed"] else "*")
        if j.id in state.get("unreleasable", {}):
            tag = "stuck"
        pr, src = priority(j, d)
        st = fmt_start(t, *fc[j.id]) if j.id in fc else "-"
        print(f"  {tag:<6}{pr:>6g} {j.id:>12} {j.name[:26]:<26} {j.project:<15}{j.eq:5.2f}{j.limit_min:>6}m  {st:<20}"
              + (j.nodes if j.active else src))
    print("  (* = not managed: user hold or exempt; pending jobs are released from the top down)")
    print("  (start: run = started; slurm = Slurm's estimate for a released job (slurm~ = its last one, now N/A);")
    print("   jm = when the manager expects to release a held job, if running jobs use their full time limits;")
    print("   Slurm may start it later)")


def cmd_list(args):
    with directives_lock():
        d = load_directives()
    jobs = query_jobs(d)
    print_list(jobs, d, load_state())
    b = budget(now(), d, cluster_usage())
    used = sum(j.eq for j in jobs if j.active)
    print(f"  total node usage: {used:.2f} node-eq running of {b['main']} budget ({b['regime']})")


def live_ids():
    jobs = json.loads(run(["squeue", "-u", USER, "-r", "--json"]).stdout)["jobs"]
    out = set()
    for j in jobs:
        J = Job(j)
        out |= {J.id, J.jobid, J.array}
    return out - {""}


def cmd_prio(args):
    with directives_lock():
        d = load_directives()
    live = live_ids()
    if args.clear:
        targets, value = args.items, None
    else:
        if len(args.items) < (1 if args.name else 2):
            sys.exit("usage: jm prio ID... N | jm prio -n REGEX N [--rule] | jm prio --clear ID...")
        targets, value = args.items[:-1], args.items[-1]
    if args.name:
        if args.rule:
            if value[0] in "+-":
                sys.exit("a rule needs an absolute priority")
            def f(d):
                rules = [r for r in d.get("priority_rules") or [] if r.get("match") != {"name": args.name}]
                d["priority_rules"] = [{"match": {"name": args.name}, "priority": float(value)}] + rules
            edit(f)
            print(f"rule: name ~ {args.name} -> {float(value):g} (also for future jobs)")
            return
        jobs = [j for j in query_jobs(d) if re.search(args.name, j.name)]
        targets = [j.id for j in jobs]
        if not targets:
            sys.exit("no job matches")
    else:
        jobs = query_jobs(d)
    byid = {}
    for j in jobs:
        for k in (j.id, j.jobid, j.array):
            if k:
                byid.setdefault(k, j)

    def f(d):
        jl = d.setdefault("jobs", {}) or {}
        d["jobs"] = jl
        pr = {str(k): v for k, v in (jl.get("priority") or {}).items() if str(k) in live}  # prune finished jobs
        for i in targets:
            if value is None:
                pr.pop(i, None)
                continue
            if value[0] in "+-":
                base = priority(byid[i], d)[0] if i in byid else float(d.get("default_priority", 50))
                pr[i] = base + float(value)
            else:
                pr[i] = float(value)
            print(f"{i} {byid[i].name if i in byid else '?'}: priority {pr[i]:g}")
        jl["priority"] = pr
        jl["adopt"] = [str(x) for x in jl.get("adopt") or [] if str(x) in live]
    edit(f)


def cmd_plan(args):
    with directives_lock():
        d = load_directives()
    state = load_state()
    t = now()
    jobs, _ = sweep(d, state, t, apply=False)
    print("\n".join(cycle(d, state, t, jobs, apply=False, why="dry run")))


def cmd_start(args):
    if daemon_pid():
        print("already running"); return
    os.makedirs(STATE_DIR, exist_ok=True)
    out = open(f"{STATE_DIR}/daemon.out", "a")
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "daemon"], stdout=out, stderr=out,
                     stdin=subprocess.DEVNULL, start_new_session=True, cwd=HOME)
    time.sleep(2)
    print(f"started pid {daemon_pid()}")


def cmd_stop(args):
    pid = daemon_pid()
    if not pid:
        print("not running"); return
    os.kill(pid, signal.SIGTERM)
    print(f"stopped {pid} (held jobs stay held; `jm start` to resume)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("daemon"); sp.add_parser("start"); sp.add_parser("stop"); sp.add_parser("now")
    p = sp.add_parser("status"); p.add_argument("-v", "--verbose", action="store_true")
    sp.add_parser("plan", help="dry run of a decision cycle")
    sp.add_parser("list", help="queue sorted by priority")
    p = sp.add_parser("prio", help="set job priorities (higher = sooner)")
    p.add_argument("items", nargs="+", help="ID... N, or N with -n, or ID... with --clear")
    p.add_argument("-n", "--name", help="regex on job names instead of ids")
    p.add_argument("--rule", action="store_true", help="with -n: keep as a rule that also applies to future jobs")
    p.add_argument("--clear", action="store_true", help="back to the default priority")
    p = sp.add_parser("cap"); p.add_argument("project"); p.add_argument("n")
    p = sp.add_parser("pause"); p.add_argument("project")
    p = sp.add_parser("resume"); p.add_argument("project")
    for c in ("adopt", "forget"):
        p = sp.add_parser(c); p.add_argument("ids", nargs="+")
    p = sp.add_parser("approve"); p.add_argument("what", nargs="?", default="all")
    p.add_argument("--hours", type=float, help="default: until the end of today's office hours")
    p = sp.add_parser("revoke"); p.add_argument("what")
    p = sp.add_parser("submit", help="sbatch --hold the job and hand it to the manager")
    p.add_argument("--prio", help="priority of the new job (else rules / project / default)")
    p.add_argument("sbatch_args", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    if args.cmd == "daemon":
        daemon()
    elif args.cmd == "start":
        cmd_start(args)
    elif args.cmd == "stop":
        cmd_stop(args)
    elif args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "now":
        open(TRIGGER, "w").close(); print("cycle requested (next sweep)")
    elif args.cmd == "list":
        cmd_list(args)
    elif args.cmd == "prio":
        cmd_prio(args)
    elif args.cmd in ("cap", "pause", "resume"):
        def f(d):
            pc = d["projects"].setdefault(args.project, {}) or {}
            d["projects"][args.project] = pc
            if args.cmd == "cap":
                if args.n.lower() == "none":
                    pc.pop("max", None)
                else:
                    pc["max"] = float(args.n)
            elif args.cmd == "pause":
                pc["paused"] = True
            else:
                pc.pop("paused", None)
        edit(f)
    elif args.cmd in ("adopt", "forget"):
        def f(d):
            jl = d.setdefault("jobs", {}) or {}
            d["jobs"] = jl
            cur = [str(x) for x in jl.get("adopt") or []]
            if args.cmd == "adopt":
                cur += [i for i in args.ids if i not in cur]
            else:
                cur = [i for i in cur if i not in args.ids]
            jl["adopt"] = cur
        edit(f)
        if args.cmd == "forget":  # hand jobs back to the user: the manager no longer touches them
            s = load_state()
            for i in args.ids:
                s["managed"].pop(i, None)
                s["user_held"].append(i)
            save_state(s)
    elif args.cmd == "approve":
        t = now()
        if args.hours:
            until = t + dt.timedelta(hours=args.hours)
        else:
            d0 = load_directives()
            until = office_end(t, d0) if is_office(t, d0) else next_office_start(t, d0).replace(
                hour=hhmm(d0["office"]["end"]).hour, minute=hhmm(d0["office"]["end"]).minute)

        def f(d):
            ap_ = [a for a in d.get("test_approvals") or [] if not a.get("until") or dt.datetime.fromisoformat(str(a["until"])) > t]
            ap_.append({"what": args.what, "until": until.isoformat(timespec="minutes")})
            d["test_approvals"] = ap_
            print(f"test lane approved for {args.what} until {until:%a %H:%M}")
        edit(f)
    elif args.cmd == "revoke":
        def f(d):
            d["test_approvals"] = [a for a in d.get("test_approvals") or [] if str(a.get("what")) != args.what]
        edit(f)
    elif args.cmd == "submit":
        sargs = [a for a in args.sbatch_args if a != "--"]
        r = run(["sbatch", "--parsable", "--hold"] + sargs)
        if r.returncode != 0:
            sys.exit(r.stderr.strip())
        jid = r.stdout.strip().split(";")[0]
        def f(d):
            jl = d.setdefault("jobs", {}) or {}
            d["jobs"] = jl
            jl["adopt"] = [str(x) for x in jl.get("adopt") or []] + [jid]
            if args.prio is not None:
                jl.setdefault("priority", {})[jid] = float(args.prio)
        edit(f)
        print(jid)


if __name__ == "__main__":
    main()
