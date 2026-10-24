"""Synthetic checks of jm.decide(): run with  ~/data/.conda_envs/SBMY/bin/python tests/test_policy.py"""
import datetime as dt, importlib.util, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("jm", f"{HERE}/jm.py"); jm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jm)
D = jm.load_directives(); D["jobs"] = {"priority": {}, "adopt": []}; D["test_approvals"] = []; D["priority_rules"] = []
D["projects"] = {k: {kk: vv for kk, vv in (v or {}).items() if kk == "match"} for k, v in D["projects"].items()}
N = [100]


def job(proj, eq=1.0, mins=600, state="PENDING", held=True, end=None, gpus=0, start=None):
    N[0] += 1
    j = {"job_id": N[0], "name": f"{proj}_{N[0]}", "job_state": [state], "state_reason": "JobHeldUser" if held else "None",
         "hold": held, "time_limit": mins, "submit_time": N[0], "batch_flag": True, "partition": "pscomp",
         "tres_req_str": f"cpu={int(eq * 128)},node=1" + (f",gres/gpu={gpus}" if gpus else ""),
         "tres_alloc_str": f"cpu={int(eq * 128)},node=1" + (f",gres/gpu={gpus}" if gpus else "")}
    if end:
        j["end_time"] = int(end.timestamp())
    J = jm.Job(j); J.project = proj; J.test = mins <= 60
    return J


def run(jobs, t, usage=0.9, d=D):
    state = {"managed": {j.id: {} for j in jobs if j.pending}, "testlane": []}
    b, mu, lu, rel, hold, notes, req = jm.decide(jobs, d, state, t, usage)
    return b, [j.project + ("*" if lane else "") for j, lane in rel], notes, req


fri11 = dt.datetime(2026, 10, 16, 11, 0); fri21 = dt.datetime(2026, 10, 16, 21, 0); wed03 = dt.datetime(2026, 10, 14, 3, 0)
# office: 3 nodes, equal priorities -> submit order
b, rel, _, _ = run([job("lulo"), job("viz"), job("fof_redo"), job("fof_redo"), job("lulo")], fri11)
assert b["main"] == 3 and rel == ["lulo", "viz", "fof_redo"], rel
# per-job priorities: explicit > rule > project > default
js = [job("lulo"), job("lulo"), job("fof_redo"), job("viz")]
js[1].name = "b7_loop99"
Dp = dict(D, jobs={"priority": {js[3].id: 90}}, priority_rules=[{"match": {"name": "^b7_loop"}, "priority": 70}],
          projects=dict(D["projects"], fof_redo={"priority": 60}))
assert [jm.priority(j, Dp)[1].split()[0] for j in js] == ["default", "rule", "project", "job"]
b, rel, _, _ = run(js, fri11, d=Dp)
assert rel == ["viz", "lulo", "fof_redo"], rel
# office: test job beyond budget needs approval, then uses the 2-node lane
jobs = [job("lulo", state="RUNNING", held=False, end=fri11 + dt.timedelta(hours=5)) for _ in range(3)] + [job("viz", mins=60, eq=0.4)]
b, rel, notes, req = run(jobs, fri11)
assert rel == [] and len(req) == 1, (rel, req)
D2 = dict(D, test_approvals=[{"what": "viz", "until": "2026-10-16T19:30"}])
b, rel, notes, req = run(jobs, fri11, d=D2)
assert rel == ["viz*"], rel
# night tiers
for usage, cap in ((0.9, 6), (0.7, 9), (0.4, 12)):
    b, rel, _, _ = run([job("fof_redo", mins=300) for _ in range(14)], fri21, usage)
    assert b["main"] == cap and len(rel) == cap, (usage, b, rel)
# office-hours protection: Wed 03:00, 12-h jobs end in office hours -> only 3 of them
b, rel, notes, _ = run([job("lulo", mins=720) for _ in range(6)] + [job("fof_redo", mins=180)], wed03)
assert rel == ["lulo"] * 3 + ["fof_redo"], rel
# Friday night: weekend -> no protection problem
b, rel, _, _ = run([job("lulo", mins=720) for _ in range(6)], fri21)
assert len(rel) == 6
# GPU job = 1 eq per GPU regardless of cores
g = job("lulo", eq=0.25, gpus=1); assert g.eq == 1.0
# backfill reservation: ref12 needs 3, 4 of 6 used, ends in 2 h -> a 5-h fof job must not jump ahead, a 1-h one may
run_ = [job("lulo", state="RUNNING", held=False, end=fri21 + dt.timedelta(hours=2)) for _ in range(4)]
big = job("ref12", eq=3, mins=600)
D3 = dict(D, jobs={"priority": {big.id: 80}})
b, rel, notes, _ = run(run_ + [big, job("fof_redo", mins=300), job("fof_redo", mins=90)], fri21, d=D3)
assert rel == ["fof_redo", "fof_redo"], (rel, [w for _, w in notes])  # after 23:00 only ref12 (3 of 6) runs
big = job("ref12", eq=6, mins=600)
D3 = dict(D, jobs={"priority": {big.id: 80}})
b, rel, notes, _ = run(run_ + [big, job("fof_redo", mins=300), job("fof_redo", mins=90)], fri21, d=D3)
assert rel == ["fof_redo"], (rel, [w for _, w in notes])  # a 6-eq job: only the 1-h job ends before 23:00
# pause and cap
D4 = dict(D, projects=dict(D["projects"], lulo={"paused": True}, viz={"max": 1}))
b, rel, _, _ = run([job("lulo"), job("viz"), job("viz")], fri11, d=D4)
assert rel == ["viz"], rel
# max_jobs: one running ref12 job blocks the next; with none running only one of two is released
D5 = dict(D, projects=dict(D["projects"], ref12={"max_jobs": 1}))
b, rel, _, _ = run([job("ref12", state="RUNNING", held=False, end=fri21 + dt.timedelta(hours=2)), job("ref12")], fri21, d=D5)
assert rel == [], rel
b, rel, _, _ = run([job("ref12"), job("ref12"), job("lulo")], fri21, d=D5)
assert rel == ["ref12", "lulo"], rel
# stops_by: a night-only job with a long time limit that stops itself at 07:30 does not count as running into office hours
tue22 = dt.datetime(2026, 10, 20, 22, 30)
js = [job("lulo", state="RUNNING", held=False, end=tue22 + dt.timedelta(hours=11)), job("ref12", eq=3, mins=675)]
b, rel, notes, _ = run(js, tue22)
assert rel == [], rel
D6 = dict(D, projects=dict(D["projects"], ref12={"stops_by": "07:30"}))
b, rel, _, _ = run(js, tue22, d=D6)
assert rel == ["ref12"], rel
# limit on RUNNING jobs: a released job that Slurm plans to start at 19:16 frees the budget until then for jobs
# that end before it (Wed 11:30, office budget 3)
wed11 = dt.datetime(2026, 10, 21, 11, 30)
g = job("ref12", eq=3, mins=675, held=False); g.start = (wed11 + dt.timedelta(hours=7, minutes=46)).timestamp()
D7 = dict(D, jobs={"priority": {g.id: 90}})
b, rel, notes, _ = run([g, job("lulo", mins=1200), job("fof_redo", mins=120), job("fof_redo", mins=120),
                        job("fof_redo", mins=120), job("fof_redo", mins=120)], wed11, d=D7)
assert rel == ["fof_redo"] * 3, (rel, [w for _, w in notes])
# the same job with an estimate within 10 min counts from now
g.start = (wed11 + dt.timedelta(minutes=5)).timestamp()
b, rel, notes, _ = run([g, job("fof_redo", mins=120)], wed11, d=D7)
assert rel == [], (rel, [w for _, w in notes])
# without any Slurm estimate it is not counted, within unscheduled_max (default 3 eq; 0 = always counted); a GPU job
# fills that room, while a CPU job would compete with the waiting g for nodes
g.start = 0
b, rel, notes, _ = run([g, job("fof_redo", eq=0.25, gpus=1, mins=120)], wed11, d=D7)
assert rel == ["fof_redo"], (rel, [w for _, w in notes])
b, rel, notes, _ = run([g, job("fof_redo", eq=0.25, gpus=1, mins=120)], wed11, d=dict(D7, unscheduled_max=0))
assert rel == [], (rel, [w for _, w in notes])
b, rel, notes, _ = run([g, job("fof_redo", mins=120)], wed11, d=D7)
assert rel == [] and "waits behind" in notes[0][1], (rel, notes)
# Slurm starts released jobs by its own priority (age): a released lower-priority job that Slurm ranks above a
# waiting higher-priority one is held again (23 Oct: fof_redo 1571 started before lulo 1561); one it ranks below stays
fri23 = dt.datetime(2026, 10, 23, 23, 0)
hi = job("lulo", mins=720, held=False); hi.slurm_prio = 1561
lo = job("fof_redo", mins=120, held=False); lo.slurm_prio = 1571
D8 = dict(D, jobs={"priority": {hi.id: 65}})
_, _, _, rel, hold, notes, _ = jm.decide([hi, lo], D8, {"managed": {hi.id: {}, lo.id: {}}, "testlane": []}, fri23, 0.9)
assert [j.id for j in hold] == [lo.id], (hold, notes)
lo.slurm_prio = 1550
_, _, _, rel, hold, notes, _ = jm.decide([hi, lo], D8, {"managed": {hi.id: {}, lo.id: {}}, "testlane": []}, fri23, 0.9)
assert hold == [], (hold, notes)
# jobs released together (no Slurm priority yet) all go, with a recheck 2 min later to catch an inversion
hi = job("lulo", mins=720); lo = job("fof_redo", mins=120)
st = {"managed": {hi.id: {}, lo.id: {}}, "testlane": []}
_, _, _, rel, hold, notes, _ = jm.decide([hi, lo], dict(D, jobs={"priority": {hi.id: 65}}), st, fri23, 0.9)
assert [j.id for j, _ in rel] == [hi.id, lo.id] and st.get("recheck_at"), (rel, notes)
# a released job whose Slurm estimate collides with a higher-priority job's slot is held, and stays held at that
# remembered estimate (no flip back to released) until it fits there
g.start = (wed11 + dt.timedelta(hours=24)).timestamp()
r = job("lulo", mins=1200, held=False); r.start = (wed11 + dt.timedelta(hours=23)).timestamp()
st = {"managed": {g.id: {}, r.id: {}}, "testlane": []}
_, _, _, rel, hold, notes, _ = jm.decide([g, r], D7, st, wed11, 0.9)
assert [j.id for j in hold] == [r.id] and st["est"][r.id] == r.start, (hold, notes)
r.held, r.start = True, 0
_, _, _, rel, hold, notes, _ = jm.decide([g, r], D7, st, wed11, 0.9)
assert rel == [] and notes and notes[0][0].id == r.id, (rel, notes)
# a lower job released earlier is re-judged once a higher one is released next to it
hi = job("ref12", eq=3, mins=675); lo = job("lulo", mins=1440, held=False); lo.slurm_prio = 1559
st = {"managed": {hi.id: {}, lo.id: {}}, "testlane": []}
_, _, _, rel, hold, notes, _ = jm.decide([hi, lo], dict(D, jobs={"priority": {hi.id: 72}}), st, fri23, 0.9)
assert [j.id for j, _ in rel] == [hi.id] and hold == [] and st.get("recheck_at"), (rel, hold, notes)
hi.held, hi.slurm_prio = False, 1561
_, _, _, rel, hold, notes, _ = jm.decide([hi, lo], dict(D, jobs={"priority": {hi.id: 72}}), st, fri23, 0.9)
assert hold == [], (hold, notes)  # Slurm ranks the gadget first: nothing to do
hi.slurm_prio = 1550
_, _, _, rel, hold, notes, _ = jm.decide([hi, lo], dict(D, jobs={"priority": {hi.id: 72}}), st, fri23, 0.9)
assert [j.id for j in hold] == [lo.id], (hold, notes)
print("all policy checks passed")
