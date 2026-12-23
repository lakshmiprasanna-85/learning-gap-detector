"""
Turning what happens in a session into long-term memory.

Two sources of facts:
  1. remember_session(): what the quiz showed (weak concepts, misconceptions, progress).
  2. extract_profile_facts(): what the student SAYS about themselves (language, goal, format).

Only long-term facts are saved. Temporary talk ("today I am tired", "right now explain loops")
is skipped, and so are careless slips and concepts we only guessed about.
"""
import re

from . import llm
from .memory import DEFAULT_AGENT

# ---------------------------------------------------------------------------
# 1. From the quiz
# ---------------------------------------------------------------------------

def _tags(name):
    return [w for w in re.findall(r"[a-z0-9]+", name.lower()) if len(w) > 2]


def _short(text, n=70):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def remember_session(store, agent, now=None, owner=DEFAULT_AGENT):
    """
    Save the long-term facts from a (finished or half-finished) session.
    Safe to call twice in one session (after the report and again after the re-test):
    the same facts are not counted twice. Returns a list of (type, key, action).
    """
    if not agent.history:
        return []

    rep = agent.report()
    sid = agent.session_id
    topic = agent.topic
    done = []

    def save(type_, key, value, cid="", label="", **kw):
        item, action = store.upsert(
            type_, key, value, label=label, topic=topic, concept_id=cid,
            tags=_tags(label), owner_agent=owner, session=sid, now=now, **kw,
        )
        done.append((type_, key, action))
        return item

    def wrong_answers(cid):
        return [h for h in agent.history if h["concept_id"] == cid and not h["correct"]]

    for cid in agent.order:
        name = agent.concepts[cid]["name"]
        state = rep["status"][cid]
        old_weak = store.find("weak_concept", cid)
        old_mis = store.find("misconception", cid)

        if state == "weak":
            wrong = wrong_answers(cid)
            if wrong and all(h.get("error_type") == "careless" for h in wrong):
                continue                                  # a slip, not a gap
            if cid in rep["roots"]:
                value = "root gap"
            else:
                deps = [agent.concepts[p]["name"] for p in rep["downstream"].get(cid, [])]
                value = "weak: depends on " + ", ".join(deps)
            save("weak_concept", cid, value, cid, name, confidence=0.7)

            if cid in rep["roots"]:
                for h in wrong:
                    if h["phase"] == "diagnostic" and h.get("error_type") == "misconception":
                        what = f"chose '{h['answer']}'"
                        if h.get("correct_answer"):
                            what += f" instead of '{h['correct_answer']}'"
                        if h.get("question"):
                            what += f" in: {_short(h['question'])}"
                        save("misconception", cid, what, cid, name, confidence=0.6)
                        break

        elif state == "shaky":
            if old_weak is not None and old_weak["status"] != "resolved":
                save("weak_concept", cid, "improving", cid, name, confidence=0.6)

        elif state == "solid":
            for old in (old_weak, old_mis):
                if old is not None and old["status"] != "resolved":
                    store.set_status(old["id"], "resolved", now=now)
                    done.append((old["type"], cid, "resolved"))

    # one summary line per session
    answered = len(agent.history)
    right = sum(1 for h in agent.history if h["correct"])
    roots = [agent.concepts[c]["name"] for c in rep["roots"]]
    summary = f"{topic}: {right}/{answered} correct; "
    summary += ("root gap: " + ", ".join(roots)) if roots else "no root gaps"
    if agent.before:
        was_weak = {c for c, v in agent.before.items() if v["status"] == "weak"}
        fixed = [agent.concepts[c]["name"] for c in agent.order
                 if c in was_weak and rep["status"][c] in ("shaky", "solid")]
        if fixed:
            summary += "; improved after re-test: " + ", ".join(fixed)
    save("history", f"history:{sid}", summary, "", topic, confidence=0.9)
    return done


# ---------------------------------------------------------------------------
# 2. From what the student says
# ---------------------------------------------------------------------------

_LANGUAGES = [
    "telugu", "hindi", "tamil", "kannada", "malayalam", "marathi", "bengali", "gujarati",
    "punjabi", "urdu", "odia", "hinglish", "english", "spanish", "french", "german",
    "japanese", "arabic", "portuguese",
]
_LANG = "(" + "|".join(_LANGUAGES) + ")"

_TEMPORARY = re.compile(
    r"\b(today|tonight|tomorrow|right now|just now|at the moment|this (morning|evening|afternoon)|"
    r"for now|currently|now)\b", re.I)

_LANG_PATTERNS = [
    re.compile(r"\b(explain\w*|teach\w*|tell\w*|speak\w*|talk\w*|answer\w*|repl\w+|respond\w*|"
               r"learn\w*|study\w*|prefer\w*|comfortable|understand\w*)\b[^.]*?\b(?:in|using|with)\s+"
               r"(?:simple\s+|easy\s+|plain\s+)?" + _LANG + r"\b", re.I),
    re.compile(r"\bmy\s+(?:preferred|first|native|main|mother)\s+(?:language|tongue)\s+is\s+" + _LANG + r"\b", re.I),
    re.compile(_LANG + r"\s+is\s+my\s+(?:preferred|first|native|main)\s+language\b", re.I),
]

_FORMATS = [
    (re.compile(r"\bstep[- ]by[- ]step\b", re.I), "step by step"),
    (re.compile(r"\b(short|brief|concise|simple)\s+explanations?\b", re.I), "short explanations"),
    (re.compile(r"\b(short|small|simple|quick)\s+examples?\b", re.I), "short examples"),
    (re.compile(r"\bmore\s+examples?\b", re.I), "more examples"),
    (re.compile(r"\b(diagrams?|pictures?|visuals?|visually)\b", re.I), "visual"),
    (re.compile(r"\banalog(y|ies)\b", re.I), "analogies"),
]
_FORMAT_TRIGGER = re.compile(
    r"\b(prefer\w*|like|want|need|please|explain\w*|show|give|with|using|learn\w* best|works? best)\b", re.I)

_GOAL_PATTERNS = [
    re.compile(r"\bmy\s+(?:long[- ]term\s+|main\s+|biggest\s+)?goal\s+is\s+(?:to\s+)?(.+)", re.I),
    re.compile(r"\bi(?:'m| am)\s+(?:preparing|studying|training)\s+for\s+(.+)", re.I),
    re.compile(r"\bi\s+want\s+to\s+((?:crack|clear|pass|get\s+into|get\s+a\s+job|become|land|ace|score)\b.+)", re.I),
    re.compile(r"\bi(?:'m| am)\s+(?:aiming\s+(?:for|to)|planning\s+to|hoping\s+to)\s+(.+)", re.I),
    re.compile(r"\bi\s+(?:aim|plan|hope)\s+to\s+(.+)", re.I),
]


def _clauses(text):
    parts = re.split(r"[.;!?\n]+|,\s*(?:but|and)\s+|\s+but\s+|\s+and\s+also\s+", str(text))
    return [p.strip() for p in parts if p and p.strip()]


def _rule_based_facts(text):
    facts = []
    seen = set()

    def add(type_, key, value):
        if key not in seen:
            seen.add(key)
            facts.append({"type": type_, "key": key, "value": value})

    for clause in _clauses(text):
        if _TEMPORARY.search(clause):
            continue                               # temporary context, not long-term
        for pat in _LANG_PATTERNS:
            m = pat.search(clause)
            if m:
                add("preference", "language", m.group(m.lastindex).capitalize())
                break
        if _FORMAT_TRIGGER.search(clause):
            for pat, name in _FORMATS:
                if pat.search(clause):
                    add("preference", "format", name)
                    break
        for pat in _GOAL_PATTERNS:
            m = pat.search(clause)
            if m:
                goal = " ".join(m.group(1).split()).strip(" ,.")
                if 3 <= len(goal) <= 100:
                    add("goal", "goal", goal)
                break
    return facts


def _valid_llm_facts(raw):
    if not isinstance(raw, list):
        return None
    out = []
    for f in raw:
        if not isinstance(f, dict):
            continue
        t, k, v = f.get("type"), f.get("key"), f.get("value")
        if t in ("goal", "preference") and isinstance(k, str) and isinstance(v, str):
            k, v = k.strip().lower(), " ".join(v.split())
            if k and v and len(v) <= 120:
                out.append({"type": t, "key": k, "value": v})
    return out


def extract_profile_facts(text, llm_module=llm):
    """
    Return [{"type": "goal"|"preference", "key": ..., "value": ...}] from free text.
    Uses llm.extract_facts (Gemini) when it exists and works, otherwise simple rules.
    """
    if not text or not str(text).strip():
        return []
    fn = getattr(llm_module, "extract_facts", None)
    if callable(fn):
        try:
            facts = _valid_llm_facts(fn(text))
            if facts is not None:
                return facts
        except Exception:
            pass                                   # fall back to the rules below
    return _rule_based_facts(text)


def remember_profile(store, text, now=None, session=None, owner=DEFAULT_AGENT, llm_module=llm):
    """Extract facts from what the student wrote and save them. Returns [(type, key, action)]."""
    done = []
    for f in extract_profile_facts(text, llm_module):
        _, action = store.upsert(
            f["type"], f["key"], f["value"], label=f["key"], source="stated",
            confidence=0.9, owner_agent=owner, session=session, now=now,
        )
        done.append((f["type"], f["key"], action))
    return done
