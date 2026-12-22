"""
Retrieval: pick only the memories that matter for the current task, then
squeeze them into one short line the LLM can read.

A query describes the current task:
    {
      "task":     "diagnose" | "explain" | "plan",
      "topic":    "SQL joins",
      "concepts": ["sql-joins.inner-join"],    # concepts being asked about right now
      "related":  ["sql-joins.keys"],          # their prerequisites
      "text":     "free text, e.g. the question",
    }
Each memory gets a score = task weight x relevance x recency x confidence.
Only the top k above MIN_SCORE are returned.
"""
import json
import math
import re
import time

from .memory import DAY, DEFAULT_AGENT, PROFILE_TYPES

# How useful each kind of memory is for each task (0 = never include).
TASK_WEIGHTS = {
    "diagnose": {"weak_concept": 1.0, "misconception": 0.0, "history": 0.8, "preference": 0.0, "goal": 0.0},
    "explain":  {"weak_concept": 0.8, "misconception": 1.0, "history": 0.0, "preference": 1.5, "goal": 0.2},
    "plan":     {"weak_concept": 1.0, "misconception": 0.0, "history": 0.8, "preference": 0.0, "goal": 1.5},
}

CONCEPT_MATCH = 3.0
RELATED_MATCH = 1.5
TOPIC_MATCH = 1.5
TAG_MATCH = 0.5
TAG_MATCH_MAX = 2
PROFILE_BASE = 2.0          # goals and preferences apply to everything the student does
HALF_LIFE_DAYS = 60.0
RECENCY_FLOOR = 0.3
STALE_FACTOR = 0.5
MIN_SCORE = 0.8
DEFAULT_K = 6


def _stems(text):
    return {w[:6] for w in re.findall(r"[a-z0-9]+", str(text).lower()) if len(w) > 2}


def _score(item, query, now):
    weights = TASK_WEIGHTS.get(query.get("task", "diagnose"), TASK_WEIGHTS["diagnose"])
    w = weights.get(item["type"], 0.0)
    if w <= 0:
        return 0.0

    concepts = set(query.get("concepts") or [])
    related = set(query.get("related") or [])
    topic = str(query.get("topic", "")).strip().lower()

    rel = 0.0
    matched = False
    cid = item.get("concept_id") or ""
    if cid and cid in concepts:
        rel += CONCEPT_MATCH
        matched = True
    elif cid and cid in related:
        rel += RELATED_MATCH
        matched = True
    if topic and str(item.get("topic", "")).strip().lower() == topic and (matched or not cid):
        rel += TOPIC_MATCH
    q_stems = _stems(query.get("text", ""))
    if q_stems and item.get("tags"):
        hits = len(q_stems & _stems(" ".join(item["tags"])))
        rel += TAG_MATCH * min(hits, TAG_MATCH_MAX)

    if item["type"] in PROFILE_TYPES:
        rel += PROFILE_BASE
    elif rel <= 0:
        return 0.0                 # performance memory with no link to this task

    age_days = max(0.0, (now - item["last_confirmed_at"]) / DAY)
    recency = max(RECENCY_FLOOR, 0.5 ** (age_days / HALF_LIFE_DAYS))
    confidence = 0.5 + 0.5 * item["confidence"]
    stale = STALE_FACTOR if item["status"] == "stale" else 1.0
    return w * rel * recency * confidence * stale


def retrieve(store, query, agent=DEFAULT_AGENT, k=DEFAULT_K, now=None, include_resolved=False):
    """Return the best memories for this query as a list of (score, item), best first."""
    now = time.time() if now is None else now
    candidates = [
        i for i in store.visible_to(agent)
        if include_resolved or i["status"] != "resolved"
    ]

    # Only the newest history line per topic is useful.
    newest = {}
    for i in candidates:
        if i["type"] == "history":
            cur = newest.get(i["topic"])
            if cur is None or i["updated_at"] > cur["updated_at"]:
                newest[i["topic"]] = i
    candidates = [i for i in candidates if i["type"] != "history" or newest.get(i["topic"]) is i]

    scored = [(_score(i, query, now), i) for i in candidates]
    scored = [(s, i) for s, i in scored if s >= MIN_SCORE]
    scored.sort(key=lambda p: (-p[0], p[1]["id"]))
    return scored[:k]


def build_context(items):
    """
    One compact line for the LLM prompt, e.g.
      Student memory: weak: Loops (root gap) | language: Telugu | goal: crack Amazon placements
    `items` can be memory items or (score, item) pairs. Empty memory -> "" (costs 0 tokens).
    """
    items = [x[1] if isinstance(x, tuple) else x for x in items]
    if not items:
        return ""

    def of(t):
        return [i for i in items if i["type"] == t]

    parts = []
    weak = [f"{i['label']} ({i['value']})" for i in of("weak_concept") if i["value"] != "improving"]
    if weak:
        parts.append("weak: " + ", ".join(weak))
    better = [i["label"] for i in of("weak_concept") if i["value"] == "improving"]
    if better:
        parts.append("improving: " + ", ".join(better))
    for i in of("misconception"):
        parts.append(f"misconception in {i['label']}: {i['value']}")
    for i in of("preference"):
        parts.append(f"{i['key']}: {i['value']}")
    for i in of("goal"):
        parts.append(f"goal: {i['value']}")
    for i in of("history"):
        parts.append(f"last session: {i['value']}")
    return "Student memory: " + " | ".join(parts)


def estimate_tokens(text):
    """Rough token count: about 4 characters per token. Good enough to compare sizes."""
    return math.ceil(len(text) / 4) if text else 0


def full_dump_json(store, agent=DEFAULT_AGENT):
    """Baseline 1: paste every visible memory item (raw JSON) into the prompt."""
    return json.dumps(store.visible_to(agent), ensure_ascii=False)


def full_dump_compact(store, agent=DEFAULT_AGENT):
    """Baseline 2: same compact format, but without picking what is relevant."""
    return build_context([i for i in store.visible_to(agent) if i["status"] != "resolved"])


def priority_concepts(store, concept_ids, agent=DEFAULT_AGENT):
    """
    Remembered ROOT GAPS that exist in this topic's graph (the agent re-checks these first).
    Dependent weak spots are not listed: they are symptoms, and the agent finds them
    on its own by walking back from a wrong answer.
    """
    ids = set(concept_ids)
    found = [
        i for i in store.visible_to(agent)
        if i["type"] == "weak_concept" and i["status"] in ("active", "stale")
        and i["value"] == "root gap" and i["concept_id"] in ids
    ]
    found.sort(key=lambda i: (-i["last_confirmed_at"], i["id"]))
    return [i["concept_id"] for i in found]
