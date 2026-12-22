"""
Study planner: a small SECOND agent that shares the same memory.

It is rule-based (no LLM) on purpose. What matters for PS08 is the access rule:
the planner can only read memories the student has shared with it
(item["shared_with"] contains "study_planner"). Everything else is invisible to it.
"""
PLANNER = "study_planner"


def build_plan(store, agent=PLANNER, days=5):
    """
    Returns {"shared": n, "goal": str, "language": str, "format": str, "steps": [{"day","title","detail"}]}
    built ONLY from what `agent` is allowed to see.
    """
    seen = store.visible_to(agent)

    def first(type_, key=None):
        for i in seen:
            if i["type"] == type_ and (key is None or i["key"] == key) and i["status"] != "resolved":
                return i["value"]
        return ""

    weak = [i for i in seen if i["type"] == "weak_concept" and i["status"] in ("active", "stale")]
    weak.sort(key=lambda i: (0 if i["value"] == "root gap" else 1, i["label"]))

    fmt = first("preference", "format")
    lang = first("preference", "language")
    how = f" Use {fmt}." if fmt else ""
    in_lang = f" Ask for explanations in {lang}." if lang else ""

    steps = []
    for n, i in enumerate(weak[: max(0, days - 1)], 1):
        if i["value"] == "root gap":
            why = "This is a root gap, so other concepts lean on it."
        elif i["value"] == "improving":
            why = "You were improving here. One more round should close it."
        else:
            why = i["value"][0].upper() + i["value"][1:] + "."
        steps.append({
            "day": n,
            "title": f"Review {i['label']}",
            "detail": f"{why} Read one short explanation, then answer 3 practice questions.{how}{in_lang}",
        })
    if steps:
        names = ", ".join(i["label"] for i in weak[: len(steps)])
        steps.append({
            "day": len(steps) + 1,
            "title": "Re-test in Gap Detector",
            "detail": f"Run the diagnostic again to check {names}.",
        })

    return {
        "shared": len(seen),
        "goal": first("goal"),
        "language": lang,
        "format": fmt,
        "steps": steps,
    }
