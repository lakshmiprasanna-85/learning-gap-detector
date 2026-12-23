"""
Evaluation for the memory layer (PS08).

Run from the project root:   python tests/evaluate_memory.py

Measures:
  1. Retrieval precision / recall           (hand-labelled queries over a 29-memory fixture)
  2. Memory update accuracy                 (no duplicates, confirm vs update, stated beats inferred)
  3. Memory delete accuracy                 (gone from store, file, export, retrieval, other agents)
  4. Sharing / authorization                (an agent only sees what is shared with it)
  5. Export / import                        (round-trip, merge, bad files rejected)
  6. Fact extraction precision / recall     (from things a student says)
  7. Long-term consistency                  (10 simulated sessions, real agent, memory reloaded each time)
  8. Personalization                        (questions needed to find the true root gaps, with / without memory)
  9. Token efficiency                       (retrieved context vs dumping all memory)

HONEST NOTE: the fixture, the labels and the simulated student are written by us. This measures
that the memory layer behaves as designed. It is not an independent benchmark and it does not
measure real students.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import llm                                                     # noqa: E402
from agent.agent import GapDetectorAgent                                  # noqa: E402
from agent.extract import extract_profile_facts, remember_profile, remember_session   # noqa: E402
from agent.memory import DAY, MemoryStore                                 # noqa: E402
from agent.planner import build_plan                                      # noqa: E402
from agent.retrieve import (build_context, estimate_tokens, full_dump_compact,         # noqa: E402
                            full_dump_json, priority_concepts, retrieve)

T0 = 1_800_000_000.0            # a fixed "now" so results never change between runs
HARD_FAILS = []
SOFT_FAILS = []


def hard(name, ok, detail=""):
    if not ok:
        HARD_FAILS.append(name)
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    return ok


def title(text):
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


def pct(x):
    return f"{100 * x:.0f}%"


# ---------------------------------------------------------------------------
# Fixture: one student, 29 memories over 5 topics
# ---------------------------------------------------------------------------

def fixture():
    s = MemoryStore("fixture", persist=False)

    def add(type_, key, value, label="", topic="", cid="", days=1, status="active",
            source="inferred", conf=0.7):
        it, _ = s.upsert(type_, key, value, label=label or key, topic=topic, concept_id=cid,
                         tags=[w for w in label.lower().split() if len(w) > 2],
                         source=source, confidence=conf, now=T0 - days * DAY)
        if status != "active":
            s.set_status(it["id"], status, now=T0 - days * DAY)
        return it["id"]

    P, Q, B, D, C = "Python basics", "SQL joins", "Photosynthesis", "Data structures", "C programming"
    ids = {}
    ids["py_loops_w"] = add("weak_concept", "python-basics.loops", "root gap", "Loops", P, "python-basics.loops", 3)
    ids["py_loops_m"] = add("misconception", "python-basics.loops", "chose '1 2 3' instead of '0 1 2' in: for i in range(3)", "Loops", P, "python-basics.loops", 3)
    ids["py_rec_w"] = add("weak_concept", "python-basics.recursion", "weak: depends on Functions", "Recursion", P, "python-basics.recursion", 3)
    ids["py_fun_w"] = add("weak_concept", "python-basics.functions", "root gap", "Functions", P, "python-basics.functions", 3)
    ids["py_fun_m"] = add("misconception", "python-basics.functions", "chose '6' instead of '8' in: def f(a): return a * 2", "Functions", P, "python-basics.functions", 3)
    ids["py_lst_w"] = add("weak_concept", "python-basics.lists", "improving", "Lists", P, "python-basics.lists", 5)
    ids["py_var_w"] = add("weak_concept", "python-basics.variables", "root gap", "Variables", P, "python-basics.variables", 40, status="resolved")
    ids["py_hist"] = add("history", "history:a1", "Python basics: 4/9 correct; root gap: Loops, Functions", "Python basics", P, "", 5)

    ids["sq_key_w"] = add("weak_concept", "sql-joins.keys", "root gap", "Primary and foreign keys", Q, "sql-joins.keys", 6)
    ids["sq_inn_w"] = add("weak_concept", "sql-joins.inner-join", "weak: depends on Primary and foreign keys", "Inner join", Q, "sql-joins.inner-join", 6)
    ids["sq_inn_m"] = add("misconception", "sql-joins.inner-join", "thinks inner join keeps unmatched rows", "Inner join", Q, "sql-joins.inner-join", 6)
    ids["sq_lef_w"] = add("weak_concept", "sql-joins.left-join", "root gap", "Left join", Q, "sql-joins.left-join", 45, status="stale")
    ids["sq_lef_m"] = add("misconception", "sql-joins.left-join", "thinks left join drops rows with no match", "Left join", Q, "sql-joins.left-join", 45, status="stale")
    ids["sq_hist"] = add("history", "history:b1", "SQL joins: 3/8 correct; root gap: Primary and foreign keys", "SQL joins", Q, "", 100)
    ids["sq_grp_w"] = add("weak_concept", "sql-joins.group-by", "root gap", "Group by", Q, "sql-joins.group-by", 6)

    ids["bi_lr_w"] = add("weak_concept", "photosynthesis.light-reactions", "root gap", "Light reactions", B, "photosynthesis.light-reactions", 10)
    ids["bi_lr_m"] = add("misconception", "photosynthesis.light-reactions", "thinks light reactions make glucose", "Light reactions", B, "photosynthesis.light-reactions", 10)
    ids["bi_ch_w"] = add("weak_concept", "photosynthesis.chloroplast", "root gap", "Chloroplast", B, "photosynthesis.chloroplast", 30, status="resolved")
    ids["bi_cc_w"] = add("weak_concept", "photosynthesis.calvin-cycle", "weak: depends on Light reactions", "Calvin cycle", B, "photosynthesis.calvin-cycle", 10)
    ids["bi_hist"] = add("history", "history:c1", "Photosynthesis: 2/6 correct; root gap: Light reactions", "Photosynthesis", B, "", 10)

    ids["ds_arr_w"] = add("weak_concept", "ds.arrays", "root gap", "Arrays", D, "ds.arrays", 20)
    ids["ds_stk_w"] = add("weak_concept", "ds.stacks", "weak: depends on Arrays", "Stacks", D, "ds.stacks", 20)
    ids["ds_stk_m"] = add("misconception", "ds.stacks", "thinks a stack removes from the front", "Stacks", D, "ds.stacks", 20)
    ids["ds_que_w"] = add("weak_concept", "ds.queues", "improving", "Queues", D, "ds.queues", 20)
    ids["ds_hist"] = add("history", "history:d1", "Data structures: 3/7 correct; root gap: Arrays", "Data structures", D, "", 20)
    ids["c_ptr_w"] = add("weak_concept", "c.pointers", "root gap", "Pointers", C, "c.pointers", 70, status="stale")

    ids["pref_lang"] = add("preference", "language", "Telugu", "language", source="stated", conf=0.9, days=12)
    ids["pref_fmt"] = add("preference", "format", "short examples", "format", source="stated", conf=0.9, days=12)
    ids["goal"] = add("goal", "goal", "crack Amazon placements", "goal", source="stated", conf=0.9, days=12)
    return s, ids


PY = ["python-basics.variables", "python-basics.conditionals", "python-basics.loops", "python-basics.functions", "python-basics.lists", "python-basics.recursion"]
SQ = ["sql-joins.keys", "sql-joins.inner-join", "sql-joins.left-join", "sql-joins.group-by"]


def queries():
    """(name, query, set of fixture ids that are truly relevant)."""
    return [
        ("diagnose Python basics",
         dict(task="diagnose", topic="Python basics", concepts=PY),
         {"py_loops_w", "py_rec_w", "py_fun_w", "py_lst_w", "py_hist"}),
        ("explain Loops",
         dict(task="explain", topic="Python basics", concepts=["python-basics.loops"], related=["python-basics.variables", "python-basics.conditionals"],
              text="what does for i in range(3) print"),
         {"py_loops_m", "py_loops_w", "pref_lang", "pref_fmt"}),
        ("explain Recursion",
         dict(task="explain", topic="Python basics", concepts=["python-basics.recursion"], related=["python-basics.functions", "python-basics.conditionals"],
              text="base case of a recursive function"),
         {"py_rec_w", "py_fun_w", "py_fun_m", "pref_lang", "pref_fmt"}),
        ("explain Inner join",
         dict(task="explain", topic="SQL joins", concepts=["sql-joins.inner-join"], related=["sql-joins.keys"],
              text="inner join rows"),
         {"sq_inn_m", "sq_inn_w", "sq_key_w", "pref_lang", "pref_fmt"}),
        ("explain Left join",
         dict(task="explain", topic="SQL joins", concepts=["sql-joins.left-join"],
              related=["sql-joins.inner-join", "sql-joins.keys"], text="left join unmatched rows"),
         {"sq_lef_m", "sq_lef_w", "sq_key_w", "sq_inn_w", "pref_lang", "pref_fmt"}),
        ("explain Light reactions",
         dict(task="explain", topic="Photosynthesis", concepts=["photosynthesis.light-reactions"], related=[],
              text="where do light reactions happen"),
         {"bi_lr_m", "bi_lr_w", "pref_lang", "pref_fmt"}),
        ("plan Python basics",
         dict(task="plan", topic="Python basics", concepts=PY),
         {"py_loops_w", "py_rec_w", "py_fun_w", "py_lst_w", "py_hist", "goal"}),
        ("plan SQL joins",
         dict(task="plan", topic="SQL joins", concepts=SQ),
         {"sq_key_w", "sq_inn_w", "sq_lef_w", "sq_grp_w", "goal"}),
        ("diagnose Photosynthesis",
         dict(task="diagnose", topic="Photosynthesis",
              concepts=["photosynthesis.light-reactions", "photosynthesis.calvin-cycle", "photosynthesis.chloroplast"]),
         {"bi_lr_w", "bi_cc_w", "bi_hist"}),
        ("diagnose Data structures",
         dict(task="diagnose", topic="Data structures", concepts=["ds.arrays", "ds.stacks", "ds.queues"]),
         {"ds_arr_w", "ds_stk_w", "ds_que_w", "ds_hist"}),
        ("explain Stacks",
         dict(task="explain", topic="Data structures", concepts=["ds.stacks"], related=["ds.arrays"],
              text="push and pop on a stack"),
         {"ds_stk_m", "ds_stk_w", "ds_arr_w", "pref_lang", "pref_fmt"}),
        ("plan a topic never studied",
         dict(task="plan", topic="Organic chemistry", concepts=["chem.alkanes"]),
         {"goal"}),
    ]


def eval_retrieval():
    title("1. RETRIEVAL: precision and recall at k=6")
    store, ids = fixture()
    print(f"   fixture: {len(store)} memories, {len(queries())} labelled queries")
    rows = []
    tp = fp = fn = 0
    btp = bfp = bfn = 0
    for name, q, rel in queries():
        rel_ids = {ids[r] for r in rel}
        got = {i["id"] for _, i in retrieve(store, q, now=T0)}
        everything = {i["id"] for i in store.list()}
        t, f, m = len(got & rel_ids), len(got - rel_ids), len(rel_ids - got)
        tp, fp, fn = tp + t, fp + f, fn + m
        bt, bf, bm = len(everything & rel_ids), len(everything - rel_ids), len(rel_ids - everything)
        btp, bfp, bfn = btp + bt, bfp + bf, bfn + bm
        p = t / len(got) if got else 1.0
        r = t / len(rel_ids)
        rows.append((name, len(got), len(rel_ids), p, r))
    print(f"   {'query':<28}{'returned':>9}{'relevant':>9}{'precision':>10}{'recall':>8}")
    for name, g, rl, p, r in rows:
        print(f"   {name:<28}{g:>9}{rl:>9}{pct(p):>10}{pct(r):>8}")
    P, R = tp / (tp + fp), tp / (tp + fn)
    bP, bR = btp / (btp + bfp), btp / (btp + bfn)
    print(f"\n   OVERALL (micro)   precision {pct(P)}   recall {pct(R)}")
    print(f"   baseline 'give the LLM everything': precision {pct(bP)}   recall {pct(bR)}")
    return P, R


# ---------------------------------------------------------------------------
# 2. Update accuracy
# ---------------------------------------------------------------------------

def eval_updates():
    title("2. UPDATES: old memory is updated, never duplicated")
    ok_all = []

    def case(name, cond):
        ok_all.append(hard(name, bool(cond)))

    def count(s, t, k):
        return len([i for i in s.list(t) if i["key"] == k])

    s = MemoryStore("u", persist=False)
    it, a = s.upsert("preference", "language", "Telugu", source="stated", now=T0)
    case("new fact is created", a == "created" and count(s, "preference", "language") == 1)
    it, a = s.upsert("preference", "language", "Telugu", source="stated", now=T0 + DAY)
    case("same fact again is confirmed, evidence +1, no duplicate",
         a == "confirmed" and it["evidence_count"] == 2 and count(s, "preference", "language") == 1)
    it, a = s.upsert("preference", "language", "  telugu ", source="stated", now=T0 + 2 * DAY)
    case("same fact with different case/spaces is still the same fact",
         a == "confirmed" and count(s, "preference", "language") == 1)
    it, a = s.upsert("preference", "language", "Hindi", source="stated", now=T0 + 3 * DAY)
    case("changed value updates in place and keeps the old value in history",
         a == "updated" and it["value"] == "Hindi" and it["versions"][-1]["value"] == "Telugu"
         and count(s, "preference", "language") == 1)
    it, a = s.upsert("preference", "language", "English", source="inferred", now=T0 + 4 * DAY)
    case("a guess cannot overwrite what the student stated", a == "ignored" and it["value"] == "Hindi")

    s = MemoryStore("u", persist=False)
    s.upsert("goal", "goal", "learn python", source="inferred", now=T0)
    it, a = s.upsert("goal", "goal", "crack Amazon placements", source="stated", now=T0 + DAY)
    case("stated value replaces an inferred one", a == "updated" and it["source"] == "stated")

    s = MemoryStore("u", persist=False)
    s.upsert("weak_concept", "loops", "root gap", concept_id="loops", session="s1", now=T0)
    it, a = s.upsert("weak_concept", "loops", "root gap", concept_id="loops", session="s1", now=T0)
    case("same fact twice in one session is not counted twice", a == "unchanged" and it["evidence_count"] == 1)
    it, a = s.upsert("weak_concept", "loops", "improving", concept_id="loops", session="s2", now=T0 + DAY)
    case("progress (root gap -> improving) updates the same item",
         a == "updated" and it["value"] == "improving" and count(s, "weak_concept", "loops") == 1)
    s.set_status(it["id"], "resolved", now=T0 + 2 * DAY)
    it, a = s.upsert("weak_concept", "loops", "root gap", concept_id="loops", session="s3", now=T0 + 3 * DAY)
    case("a resolved gap that comes back is reopened, not duplicated",
         it["status"] == "active" and count(s, "weak_concept", "loops") == 1)

    s = MemoryStore("u", persist=False)
    it, _ = s.upsert("weak_concept", "loops", "root gap", now=T0)
    s.refresh_staleness(now=T0 + 31 * DAY)
    stale_ok = it["status"] == "stale"
    it, a = s.upsert("weak_concept", "loops", "root gap", now=T0 + 32 * DAY)
    case("old memory goes stale after 30 days, and is revived when confirmed",
         stale_ok and a == "confirmed" and it["status"] == "active")

    s = MemoryStore("u", persist=False)
    it, _ = s.upsert("preference", "language", "Telugu", now=T0)
    it = s.edit(it["id"], "Tamil", now=T0 + DAY)
    case("student edit changes the value, marks it stated, full confidence",
         it["value"] == "Tamil" and it["source"] == "stated" and it["confidence"] == 1.0
         and it["versions"][-1]["value"] == "Telugu")

    s = MemoryStore("u", persist=False)
    s.upsert("weak_concept", "a", "root gap", now=T0)
    s.refresh_staleness(now=T0 + 31 * DAY)
    gone = s.forget_old(now=T0 + 31 * DAY + 181 * DAY)
    case("forget_old removes items stale for 180+ days", gone == 1 and len(s) == 0)
    return all(ok_all), len(ok_all)


# ---------------------------------------------------------------------------
# 3. Delete accuracy
# ---------------------------------------------------------------------------

def eval_deletes():
    title("3. DELETES: removed means removed")
    tmp = tempfile.mkdtemp()
    s = MemoryStore("Delete Test", directory=tmp)
    a, _ = s.upsert("preference", "language", "Telugu", source="stated", now=T0)
    b, _ = s.upsert("goal", "goal", "crack Amazon placements", source="stated", now=T0)
    c, _ = s.upsert("weak_concept", "loops", "root gap", concept_id="loops", topic="Python basics", now=T0)
    s.set_sharing(a["id"], ["study_planner"])
    q = dict(task="explain", topic="Python basics", concepts=["loops"])

    hard("delete returns True for an existing item", s.delete(a["id"]) is True)
    hard("deleted item is gone from the store", s.get(a["id"]) is None and len(s) == 2)
    hard("other items are untouched", s.get(b["id"]) is not None and s.get(c["id"]) is not None)
    hard("deleting an unknown id returns False and changes nothing", s.delete("nope") is False and len(s) == 2)
    hard("deleted item is gone from the saved file", "Telugu" not in open(s.path, encoding="utf-8").read())
    hard("deleted item is gone after reloading from disk",
         MemoryStore("Delete Test", directory=tmp).get(a["id"]) is None)
    hard("deleted item is gone from the export", "Telugu" not in s.export_json())
    hard("deleted item is never retrieved", all(i["id"] != a["id"] for _, i in retrieve(s, q, now=T0)))
    hard("deleted item disappears for the agent it was shared with",
         all(i["id"] != a["id"] for i in s.visible_to("study_planner")))
    it, act = s.upsert("preference", "language", "Hindi", source="stated", now=T0 + DAY)
    hard("a deleted fact can be re-added fresh (no old versions come back)",
         act == "created" and it["evidence_count"] == 1 and it["versions"] == [])
    s.clear()
    hard("clear() empties memory and the file", len(s) == 0 and MemoryStore("Delete Test", directory=tmp).list() == [])


# ---------------------------------------------------------------------------
# 4. Sharing and authorization
# ---------------------------------------------------------------------------

def eval_sharing():
    title("4. SHARING: an agent only sees what it is allowed to see")
    s = MemoryStore("share", persist=False)
    lang, _ = s.upsert("preference", "language", "Telugu", source="stated", now=T0)
    goal, _ = s.upsert("goal", "goal", "crack Amazon placements", source="stated", now=T0)
    weak, _ = s.upsert("weak_concept", "loops", "root gap", concept_id="loops", topic="Python basics", now=T0)
    plan_q = dict(task="plan", topic="Python basics", concepts=["loops"])

    hard("by default another agent sees nothing", s.visible_to("study_planner") == [])
    hard("by default retrieval for another agent is empty", retrieve(s, plan_q, agent="study_planner", now=T0) == [])
    hard("the owner agent always sees its own items", len(s.visible_to("gap_detector")) == 3)
    s.set_sharing(goal["id"], ["study_planner"])
    seen = {i["id"] for i in s.visible_to("study_planner")}
    hard("a shared item becomes visible to that agent only", seen == {goal["id"]})
    got = {i["id"] for _, i in retrieve(s, plan_q, agent="study_planner", now=T0)}
    hard("retrieval for the other agent returns only the shared item", got == {goal["id"]})
    hard("sharing with one agent does not leak to a third",
         s.visible_to("third_agent") == [])
    s.set_sharing(goal["id"], [])
    hard("un-sharing hides it again", s.visible_to("study_planner") == [])
    s.set_sharing(lang["id"], ["study_planner", "gap_detector"])
    hard("owner is never listed in shared_with", s.get(lang["id"])["shared_with"] == ["study_planner"])
    hard("context for another agent contains no unshared facts",
         "Amazon" not in build_context(retrieve(s, plan_q, agent="study_planner", now=T0)))

    # the second agent (study planner) only plans from what was shared with it
    p = MemoryStore("planner", persist=False)
    g, _ = p.upsert("goal", "goal", "crack Amazon placements", source="stated", now=T0)
    lp, _ = p.upsert("weak_concept", "loops", "root gap", label="Loops", topic="Python basics", concept_id="loops", now=T0)
    fn, _ = p.upsert("weak_concept", "functions", "root gap", label="Functions", topic="Python basics", concept_id="functions", now=T0)
    lang, _ = p.upsert("preference", "language", "Telugu", source="stated", now=T0)
    hard("planner with nothing shared gets an empty plan",
         build_plan(p)["shared"] == 0 and build_plan(p)["steps"] == [])
    p.set_sharing(lp["id"], ["study_planner"])
    plan = build_plan(p)
    text = str(plan)
    hard("planner plans only the shared weak spot", [x["title"] for x in plan["steps"]][0] == "Review Loops"
         and "Functions" not in text)
    hard("planner never sees an unshared goal or language", "Amazon" not in text and "Telugu" not in text)
    p.set_sharing(g["id"], ["study_planner"])
    p.set_sharing(lang["id"], ["study_planner"])
    plan = build_plan(p)
    hard("after sharing, the planner uses the goal and language",
         plan["goal"] == "crack Amazon placements" and "Telugu" in plan["steps"][0]["detail"])
    p.delete(lp["id"])
    hard("a deleted memory disappears from the plan", "Loops" not in str(build_plan(p)))


# ---------------------------------------------------------------------------
# 5. Export / import
# ---------------------------------------------------------------------------

def eval_portability():
    title("5. PORTABILITY: export, import, bad files")
    src, _ = fixture()
    dump = src.export_json()

    dst = MemoryStore("other device", persist=False)
    n = dst.import_json(dump, mode="replace")
    same = sorted((i["type"], i["key"], i["value"], i["status"]) for i in src.list()) == \
        sorted((i["type"], i["key"], i["value"], i["status"]) for i in dst.list())
    hard("export -> import (replace) gives an identical memory", same and n == len(src))

    q = dict(task="explain", topic="Python basics", concepts=["loops"], related=["variables"])
    hard("retrieval gives the same answer on the new device",
         [i["key"] for _, i in retrieve(src, q, now=T0)] == [i["key"] for _, i in retrieve(dst, q, now=T0)])

    # merge keeps the newer version of a fact, and adds what is new
    a = MemoryStore("a", persist=False)
    a.upsert("preference", "language", "Telugu", source="stated", now=T0)
    b = MemoryStore("b", persist=False)
    b.upsert("preference", "language", "Hindi", source="stated", now=T0 + DAY)
    b.upsert("goal", "goal", "crack Amazon placements", source="stated", now=T0)
    a.import_json(b.export_json(), mode="merge")
    hard("merge keeps the newer value and adds new facts, no duplicates",
         a.find("preference", "language")["value"] == "Hindi" and a.find("goal", "goal") is not None and len(a) == 2)
    a.import_json(a.export_json(), mode="merge")
    hard("importing the same file twice changes nothing", len(a) == 2)
    old = MemoryStore("c", persist=False)
    old.upsert("preference", "language", "Tamil", source="stated", now=T0 - DAY)
    a.import_json(old.export_json(), mode="merge")
    hard("an older value does not overwrite a newer one", a.find("preference", "language")["value"] == "Hindi")

    bad = {
        "not json": "{{{",
        "not an object": "[1, 2]",
        "wrong version": '{"schema_version": 99, "items": []}',
        "missing items": '{"schema_version": 1}',
        "bad type": '{"schema_version": 1, "items": [{"type": "secret", "key": "a", "value": "b"}]}',
        "empty value": '{"schema_version": 1, "items": [{"type": "goal", "key": "a", "value": ""}]}',
        "duplicate key": '{"schema_version": 1, "items": [{"type": "goal", "key": "a", "value": "x"}, '
                         '{"type": "goal", "key": "a", "value": "y"}]}',
        "bad number": '{"schema_version": 1, "items": [{"type": "goal", "key": "a", "value": "x", "confidence": "high"}]}',
    }
    for name, text in bad.items():
        target = MemoryStore("t", persist=False)
        target.upsert("goal", "goal", "keep me", now=T0)
        before = target.export_json()
        try:
            target.import_json(text, mode="replace")
            raised = False
        except ValueError:
            raised = True
        hard(f"bad file rejected and memory untouched: {name}", raised and target.export_json() == before)

    # saved file survives a restart; a corrupt file does not crash
    tmp = tempfile.mkdtemp()
    s1 = MemoryStore("Prasu T", directory=tmp)
    s1.upsert("preference", "language", "Telugu", source="stated", now=T0)
    s2 = MemoryStore("Prasu T", directory=tmp)
    hard("memory survives closing and reopening the app", s2.find("preference", "language")["value"] == "Telugu")
    with open(s1.path, "w", encoding="utf-8") as f:
        f.write("{ broken")
    s3 = MemoryStore("Prasu T", directory=tmp)
    hard("a corrupt memory file does not crash the app", len(s3) == 0 and os.path.exists(s1.path + ".bad"))
    hard("two students never share a file",
         MemoryStore("Someone Else", directory=tmp).path != MemoryStore("Prasu T", directory=tmp).path)


# ---------------------------------------------------------------------------
# 6. Extraction
# ---------------------------------------------------------------------------

EXTRACT_CASES = [
    ("Please explain in Telugu", {("preference", "language", "telugu")}),
    ("I want to crack Amazon placements", {("goal", "goal", "crack amazon placements")}),
    ("I prefer short examples", {("preference", "format", "short examples")}),
    ("Explain things step by step please", {("preference", "format", "step by step")}),
    ("My goal is to clear GATE", {("goal", "goal", "clear gate")}),
    ("I'm preparing for campus interviews", {("goal", "goal", "campus interviews")}),
    ("My preferred language is Hindi and I like diagrams",
     {("preference", "language", "hindi"), ("preference", "format", "visual")}),
    ("Today I am tired, can we go slow", set()),
    ("Right now just explain loops", set()),
    ("I am studying for my exams tomorrow", set()),
    ("What is a for loop in Python?", set()),
    ("I will have lunch and then continue", set()),
    ("Telugu works best for me", {("preference", "language", "telugu")}),     # known miss
]


def eval_extraction():
    title("6. EXTRACTION: long-term facts from what a student says")
    tp = fp = fn = 0
    misses, extras = [], []
    for text, expected in EXTRACT_CASES:
        got = {(f["type"], f["key"], f["value"].lower()) for f in extract_profile_facts(text, llm_module=object())}
        tp += len(got & expected)
        fp += len(got - expected)
        fn += len(expected - got)
        misses += [(text, e) for e in expected - got]
        extras += [(text, g) for g in got - expected]
    P, R = tp / (tp + fp) if tp + fp else 1.0, tp / (tp + fn)
    print(f"   {len(EXTRACT_CASES)} utterances (4 contain only temporary talk or no fact)")
    print(f"   precision {pct(P)}   recall {pct(R)}   (rule-based; Gemini extract_facts replaces it if present)")
    for t, e in misses:
        print(f"   missed: {t!r} -> {e}")
    for t, g in extras:
        print(f"   wrongly saved: {t!r} -> {g}")

    class Broken:                      # a Gemini function that crashes or returns junk must not break us
        @staticmethod
        def extract_facts(text):
            raise RuntimeError("api down")

    class Junk:
        @staticmethod
        def extract_facts(text):
            return "not a list"

    class Good:
        @staticmethod
        def extract_facts(text):
            return [{"type": "preference", "key": "Language", "value": "Tamil"}, {"type": "evil", "key": "x", "value": "y"}]

    t = "Please explain in Telugu"
    hard("falls back to rules when the LLM function crashes",
         extract_profile_facts(t, Broken)[0]["value"] == "Telugu")
    hard("falls back to rules when the LLM returns junk",
         extract_profile_facts(t, Junk)[0]["value"] == "Telugu")
    got = extract_profile_facts(t, Good)
    hard("uses the LLM facts when valid and drops invalid ones",
         got == [{"type": "preference", "key": "language", "value": "Tamil"}])
    s = MemoryStore("e", persist=False)
    remember_profile(s, "Please explain in Telugu", now=T0, llm_module=object())
    remember_profile(s, "Please explain in Telugu", now=T0 + DAY, llm_module=object())
    hard("saying the same thing twice does not duplicate memory", len(s) == 1 and s.list()[0]["evidence_count"] == 2)
    return P, R


# ---------------------------------------------------------------------------
# 7. Long-term consistency (real agent + simulated student)
# ---------------------------------------------------------------------------

def descendants_wrong(agent, roots):
    wrong = set(roots)
    for cid in agent.concepts:
        if agent.ancestors(cid) & set(roots):
            wrong.add(cid)
    return wrong


def run_session(topic, roots, store, use_memory, retest_fixed=False, now=T0):
    """One full session with a simulated student who is wrong exactly on roots + their descendants."""
    priority = None
    if use_memory:
        probe = GapDetectorAgent(topic)
        priority = priority_concepts(store, probe.concepts.keys())
    agent = GapDetectorAgent(topic, priority=priority)
    wrong = descendants_wrong(agent, roots)
    asked_order = []
    while True:
        q = agent.get_question()
        if q is None:
            break
        asked_order.append(q["concept_id"])
        correct = q["concept_id"] not in wrong
        agent.submit_answer(q["answer"] if correct else [o for o in q["options"] if o != q["answer"]][0])
    if retest_fixed and agent.phase == "report":
        agent.start_retest()
        while True:
            q = agent.get_question()
            if q is None:
                break
            agent.submit_answer(q["answer"])          # student has learned it now
    return agent, wrong, asked_order


# true root gaps per session; the student improves, regresses and improves again
SCHEDULE = [
    ({"python-basics.conditionals"}, False), ({"python-basics.conditionals"}, True), ({"python-basics.conditionals"}, False), (set(), False),
    ({"python-basics.functions"}, False), ({"python-basics.functions"}, False), ({"python-basics.functions", "python-basics.loops"}, False), ({"python-basics.loops"}, False),
    (set(), False), ({"python-basics.variables"}, False),
]


def eval_consistency():
    title("7. LONG-TERM CONSISTENCY: 10 sessions, memory reloaded from disk each time")
    tmp = tempfile.mkdtemp()
    topic = "Python basics"
    all_ok = True
    for n, (roots, retest) in enumerate(SCHEDULE, 1):
        store = MemoryStore("Sim Student", directory=tmp)             # new "device": reload from file
        now = T0 + n * 3 * DAY
        if n == 1:
            remember_profile(store, "Please explain in Telugu", now=now, llm_module=object())
        if n == 3:
            remember_profile(store, "I want to crack Amazon placements", now=now, llm_module=object())
        if n == 5:
            remember_profile(store, "Please explain in Hindi", now=now, llm_module=object())
        if n == 8:
            store.upsert("preference", "language", "English", source="inferred", now=now)   # a wrong guess
        if n == 9:
            remember_profile(store, "My goal is to clear GATE", now=now, llm_module=object())

        agent, wrong, _ = run_session(topic, roots, store, True, retest_fixed=retest, now=now)
        remember_session(store, agent, now=now)
        if retest:
            remember_session(store, agent, now=now)                    # called again after the re-test

        store = MemoryStore("Sim Student", directory=tmp)
        active = {i["key"] for i in store.list("weak_concept", "active")}
        resolved = {i["key"] for i in store.list("weak_concept", "resolved")}
        roots_mem = {i["key"] for i in store.list("weak_concept", "active") if i["value"] == "root gap"}
        keys = [(i["type"], i["key"]) for i in store.list()]
        if retest:
            # A re-test now asks up to two questions per weak concept, so a
            # student who has learned it should close every diagnosed gap.
            ok = (not active
                  and roots_mem == set()
                  and wrong <= resolved
                  and not (resolved & active)
                  and len(keys) == len(set(keys)))
        else:
            ok = (active == wrong
                  and roots_mem == roots
                  and not (resolved & active)
                  and len(keys) == len(set(keys)))
        all_ok &= ok
        print(f"   session {n:>2}: true gaps {sorted(roots) or '-'!s:<24} memory active={len(active)} "
              f"resolved={len(resolved)}  {'ok' if ok else 'MISMATCH'}")

    store = MemoryStore("Sim Student", directory=tmp)
    hard("memory matches the true weak concepts after every session", all_ok)
    hard("one history line per session", len(store.list("history")) == len(SCHEDULE))
    lang = [i for i in store.list("preference") if i["key"] == "language"]
    hard("language is stored once and follows the student's latest statement",
         len(lang) == 1 and lang[0]["value"] == "Hindi" and lang[0]["versions"][-1]["value"] == "Telugu")
    hard("a later guess did not overwrite the stated language", lang[0]["value"] != "English")
    goal = [i for i in store.list("goal")]
    hard("goal is stored once and updated when it changes",
         len(goal) == 1 and goal[0]["value"] == "clear GATE" and goal[0]["versions"][-1]["value"] == "crack Amazon placements")
    store.refresh_staleness(now=T0 + 400 * DAY)
    hard("a year later, unconfirmed gaps are stale (kept but discounted)",
         all(i["status"] != "active" for i in store.list("weak_concept") if i["status"] != "resolved"))


# ---------------------------------------------------------------------------
# 8. Personalization
# ---------------------------------------------------------------------------

def questions_until_found(asked_order, roots):
    """How many questions were asked before every true root gap had been asked about."""
    need, seen = set(roots), set()
    for n, cid in enumerate(asked_order, 1):
        seen.add(cid)
        if need <= seen:
            return n
    return len(asked_order)


def eval_personalization():
    title("8. PERSONALIZATION: does memory help the agent find the gaps faster?")
    topic = "Python basics"
    same = [{"python-basics.conditionals"}, {"python-basics.functions"}, {"python-basics.loops"}, {"python-basics.recursion"}, {"python-basics.lists"}, {"python-basics.variables"},
            {"python-basics.functions", "python-basics.loops"}, {"python-basics.conditionals", "python-basics.functions"}]
    changed = [({"python-basics.conditionals"}, {"python-basics.recursion"}), ({"python-basics.loops"}, {"python-basics.functions"}), ({"python-basics.functions"}, {"python-basics.lists"}),
               ({"python-basics.variables"}, {"python-basics.conditionals"}), ({"python-basics.recursion"}, {"python-basics.loops"}), ({"python-basics.lists"}, {"python-basics.functions"})]

    def measure(remembered, truth):
        store = MemoryStore("p", persist=False)
        a1, _, _ = run_session(topic, remembered, store, False)
        remember_session(store, a1, now=T0)
        _, _, base = run_session(topic, truth, store, False)
        _, _, mem = run_session(topic, truth, store, True)
        return (questions_until_found(base, truth), questions_until_found(mem, truth), len(base), len(mem))

    for label, cases in (("same gaps as last time", [(r, r) for r in same]),
                         ("gaps changed since last time", changed)):
        res = [measure(r, t) for r, t in cases]
        n = len(res)
        b, m = sum(x[0] for x in res) / n, sum(x[1] for x in res) / n
        tb, tm = sum(x[2] for x in res) / n, sum(x[3] for x in res) / n
        better = sum(1 for x in res if x[1] < x[0])
        worse = sum(1 for x in res if x[1] > x[0])
        print(f"   {label} ({n} students)")
        print(f"      questions until every root gap was asked: {b:.2f} without memory -> {m:.2f} with memory "
              f"(better in {better}, worse in {worse})")
        print(f"      questions in the whole diagnostic:        {tb:.2f} -> {tm:.2f}")

    # Did the explanation prompt get the right personal context?
    store, ids = fixture()
    cases = [
        ("python-basics.loops", ["python-basics.variables", "python-basics.conditionals"], "Python basics", ["Telugu", "short examples", "1 2 3"]),
        ("python-basics.functions", ["python-basics.variables"], "Python basics", ["Telugu", "short examples", "'6' instead of '8'"]),
        ("sql-joins.inner-join", ["sql-joins.keys"], "SQL joins", ["Telugu", "short examples", "unmatched rows"]),
        ("photosynthesis.light-reactions", [], "Photosynthesis", ["Telugu", "short examples", "make glucose"]),
    ]
    other_topics = {"Python basics": ["SQL", "Photosynthesis", "Stack"],
                    "SQL joins": ["Python", "Photosynthesis", "Stack"],
                    "Photosynthesis": ["Python", "SQL", "Stack"]}
    need = hit = leaks = 0
    for cid, rel, topic_, wants in cases:
        ctx = build_context(retrieve(store, dict(task="explain", topic=topic_, concepts=[cid], related=rel), now=T0))
        need += len(wants)
        hit += sum(1 for w in wants if w in ctx)
        leaks += sum(1 for w in other_topics[topic_] if w in ctx) + (1 if "Amazon" in ctx else 0)
    print(f"   explain-prompt context: language + format + this concept's misconception present "
          f"{hit}/{need}, leaked facts from other topics: {leaks}")
    hard("explain context carries language, format and the right misconception", hit == need, f"{hit}/{need}")
    hard("explain context never leaks other topics or unrelated goals", leaks == 0, f"{leaks} leaks")


# ---------------------------------------------------------------------------
# 9. Token efficiency
# ---------------------------------------------------------------------------

def eval_tokens():
    title("9. TOKEN EFFICIENCY (about 4 characters per token)")
    store, _ = fixture()
    full_json = estimate_tokens(full_dump_json(store))
    full_comp = estimate_tokens(full_dump_compact(store))
    toks = []
    for name, q, _ in queries():
        toks.append(estimate_tokens(build_context(retrieve(store, q, now=T0))))
    avg = sum(toks) / len(toks)
    print(f"   memory in prompt per request (29-memory fixture):")
    print(f"      all memory as raw JSON:          {full_json:>5} tokens")
    print(f"      all memory, compact format:      {full_comp:>5} tokens")
    print(f"      retrieved + compact (ours):      {avg:>5.0f} tokens on average (min {min(toks)}, max {max(toks)})")
    print(f"      saved vs raw JSON: {pct(1 - avg / full_json)}    saved vs compact dump: {pct(1 - avg / full_comp)}")
    hard("retrieved context is smaller than dumping everything", avg < full_comp < full_json)
    hard("a student with no memory costs 0 tokens", estimate_tokens(build_context([])) == 0)
    return 1 - avg / full_json, 1 - avg / full_comp


# ---------------------------------------------------------------------------

def main():
    P, R = eval_retrieval()
    upd_ok, n_upd = eval_updates()
    eval_deletes()
    eval_sharing()
    eval_portability()
    eP, eR = eval_extraction()
    eval_consistency()
    eval_personalization()
    saved_json, saved_comp = eval_tokens()

    title("SUMMARY")
    print(f"   retrieval precision {pct(P)}, recall {pct(R)}")
    print(f"   extraction precision {pct(eP)}, recall {pct(eR)}")
    print(f"   tokens saved: {pct(saved_json)} vs raw JSON, {pct(saved_comp)} vs compact dump")
    print(f"   hard checks failed: {len(HARD_FAILS)}")
    for f in HARD_FAILS:
        print(f"      - {f}")
    print("\n   Reminder: fixture, labels and simulated student are self-written; this tests the design, "
          "not real students.")
    sys.exit(1 if HARD_FAILS else 0)


if __name__ == "__main__":
    main()
