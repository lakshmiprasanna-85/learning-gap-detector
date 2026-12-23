"""
LLM layer.

Everything that touches Gemini lives here, behind the small functions the rest
of the app already calls:

    generate_concept_graph(topic)
    generate_questions(concept_id, difficulty, n)
    grade_answer(question, student_answer)
    explain_concept(concept_name, weak_reason, memory_context)
    extract_facts(text)

Three rules keep this reliable enough for a live demo on a free API key:

  1. Cache first. Every model answer is validated and saved as JSON under
     data/cache/. The next call reads the file, so a concept always returns the
     same ids and the same questions even if the quota is gone.
  2. Validate everything. A model reply is repaired or rejected here; a broken
     reply can never crash the quiz.
  3. Degrade gracefully. Demo topics fall back to the committed cache, then to
     a small built-in Python set. grade_answer never needs the network at all.
"""
import hashlib
import json
import os
import re
import tempfile
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:                                    # .env is optional; the app works without it
    from dotenv import load_dotenv

    load_dotenv(os.path.join(_ROOT, ".env"))
except Exception:
    pass

CACHE_DIR = os.path.join(_ROOT, "data", "cache")
CACHE_VERSION = 1

DEFAULT_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash")
MIN_CONCEPTS = 3
MAX_CONCEPTS = 8
MAX_QUESTIONS = 8

DEMO_TOPICS = ("Python basics", "SQL joins", "Photosynthesis")


class LLMUnavailable(RuntimeError):
    """Gemini is not configured, is out of quota, or returned something unusable."""


def cached_topics():
    """Topics whose concept graph is committed under data/cache/ (offline demo)."""
    return [t for t in DEMO_TOPICS
            if os.path.isfile(os.path.join(CACHE_DIR, f"graph-{_slug(t)}.json"))]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).strip().lower()).strip("-") or "topic"


def _concept_slug(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).strip().lower()).strip("-")


def _concept_id(topic, raw):
    """'SQL joins' + 'inner-join' -> 'sql-joins.inner-join' (idempotent)."""
    topic_slug = _slug(topic)
    tail = str(raw or "").strip()
    head, sep, rest = tail.partition(".")
    if sep and _slug(head) == topic_slug:
        tail = rest
    if tail.lower().startswith(topic_slug + "-"):
        tail = tail[len(topic_slug) + 1:]
    tail = _concept_slug(tail)
    return f"{topic_slug}.{tail}" if tail else topic_slug


def _norm(text):
    return re.sub(r"\s+", " ", str(text or "").strip())


def _text(value, limit=0):
    value = _norm(value)
    if limit and len(value) > limit:
        value = value[: limit - 1].rstrip() + "…"
    return value


def _cache_path(filename):
    return os.path.join(CACHE_DIR, filename)


def _read_cache(filename):
    try:
        with open(_cache_path(filename), "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and data.get("schema_version") == CACHE_VERSION:
            return data
    except (OSError, ValueError):
        pass
    return None


def _write_cache(filename, payload):
    """Atomic write: a crash mid-write never leaves a half JSON file behind."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    payload = dict(payload, schema_version=CACHE_VERSION, cached_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    fd, tmp = tempfile.mkstemp(dir=CACHE_DIR, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, _cache_path(filename))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ---------------------------------------------------------------------------
# Gemini access
# ---------------------------------------------------------------------------

def _api_key():
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_API_KEY"):
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    # Streamlit Community Cloud and Streamlit secrets keep keys here.
    path = os.path.join(_ROOT, ".streamlit", "secrets.toml")
    if os.path.isfile(path):
        try:
            import tomllib
            with open(path, "rb") as f:
                data = tomllib.load(f)
            candidates = [data.get("GEMINI_API_KEY")]
            gemini = data.get("gemini")
            if isinstance(gemini, dict):
                candidates.append(gemini.get("api_key"))
            for value in candidates:
                if isinstance(value, str) and value.strip():
                    return value.strip()
        except Exception:
            pass
        try:                                  # Python 3.10 has no tomllib
            with open(path, "r", encoding="utf-8") as f:
                match = re.search(r'^\s*GEMINI_API_KEY\s*=\s*["\']([^"\']+)["\']', f.read(), re.M)
            if match:
                return match.group(1).strip()
        except Exception:
            pass
    return ""


def has_gemini():
    """True when an API key is configured (the network is only touched after this)."""
    return bool(_api_key())


def _models():
    preferred = os.environ.get("GEMINI_MODEL", "").strip()
    return tuple(dict.fromkeys([preferred] + list(DEFAULT_MODELS))) if preferred else DEFAULT_MODELS


def _client():
    try:
        from google import genai
    except Exception as exc:                      # package not installed
        raise LLMUnavailable("google-genai is not installed (pip install -r requirements.txt)") from exc
    try:
        return genai.Client(api_key=_api_key())
    except Exception as exc:
        raise LLMUnavailable(f"could not create the Gemini client: {exc}") from exc


def _response_text(response):
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    parts = []
    for candidate in getattr(response, "candidates", None) or []:
        for part in getattr(getattr(candidate, "content", None), "parts", None) or []:
            if isinstance(getattr(part, "text", None), str):
                parts.append(part.text)
    return "\n".join(parts).strip()


_RETRY_MARKERS = ("429", "resource_exhausted", "rate limit", "quota",
                  "500", "503", "unavailable", "overloaded", "deadline", "timeout")


def _retryable(exc):
    text = str(exc).lower()
    return any(marker in text for marker in _RETRY_MARKERS)


def _call(prompt, json_mode):
    """Ask Gemini for text or JSON. Tries the configured models in order.

    A quota or transient error gets one short retry per model, because the free
    tier occasionally returns 429 on the first attempt and succeeds on the next.
    """
    client = _client()
    try:
        from google.genai import types
    except Exception as exc:
        raise LLMUnavailable("google-genai is not installed") from exc

    errors = []
    for model in _models():
        for attempt in (1, 2):
            try:
                config = types.GenerateContentConfig(
                    temperature=0.4 if json_mode else 0.6,
                    response_mime_type="application/json" if json_mode else "text/plain",
                    max_output_tokens=2048 if json_mode else 900,
                )
                response = client.models.generate_content(model=model, contents=prompt, config=config)
                text = _response_text(response)
                if text:
                    return text, model
                errors.append(f"{model}: empty response")
                break
            except Exception as exc:              # quota, bad key, retired model...
                errors.append(f"{model}: {exc}")
                if attempt == 1 and _retryable(exc):
                    time.sleep(1.5)
                    continue
                break
    raise LLMUnavailable("; ".join(errors[-2:]) or "Gemini call failed")


def _parse_json(text):
    text = str(text).strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except ValueError:
                continue
    raise LLMUnavailable("Gemini did not return valid JSON")


def _gemini_json(prompt):
    text, model = _call(prompt, json_mode=True)
    return _parse_json(text), model


def _gemini_text(prompt):
    text, model = _call(prompt, json_mode=False)
    return text, model


# ---------------------------------------------------------------------------
# 1. Concept graph
# ---------------------------------------------------------------------------

_GRAPH_PROMPT = """You design prerequisite graphs for a learning diagnostic.

Topic: {topic}

Return one JSON object:
{{"topic": "{topic}", "concepts": [{{"id": "...", "name": "...", "prerequisites": ["..."]}}]}}

Rules:
- 5 to 8 concepts, ordered from foundations to the most advanced.
- id is short, lowercase, words joined by dashes (for example "inner-join"). Do not add a topic prefix.
- name is a short human title (for example "INNER JOIN").
- prerequisites lists ids of concepts that must be understood first, and only ids that appear in this list.
- No cycles. The first concept usually has no prerequisites.
- An edge means "you need the prerequisite to understand this concept". Do not add weak or optional links.
- Use only standard, well-established curriculum for this topic.
"""


def _normalize_graph(topic, raw):
    """Turn any model-shaped graph into the exact shape agent.py expects."""
    concepts = raw.get("concepts") if isinstance(raw, dict) else raw
    if not isinstance(concepts, list):
        return None

    items, mapping = [], {}
    for c in concepts:
        if not isinstance(c, dict):
            continue
        name = _text(c.get("name") or c.get("id"))
        raw_id = _text(c.get("id") or name)
        if not name or not raw_id:
            continue
        cid = _concept_id(topic, raw_id)
        if any(i["id"] == cid for i in items):
            continue
        prereqs = c.get("prerequisites") if isinstance(c.get("prerequisites"), list) else []
        items.append({"id": cid, "name": name, "prereqs": prereqs})
        mapping[raw_id.strip().lower()] = cid
        mapping[_concept_slug(raw_id)] = cid
        mapping[name.strip().lower()] = cid
        mapping[_concept_slug(name)] = cid

    if len(items) < MIN_CONCEPTS:
        return None
    items = items[:MAX_CONCEPTS]
    valid = {i["id"] for i in items}

    out = []
    for item in items:
        prereqs = []
        for p in item["prereqs"]:
            key = str(p).strip().lower()
            pid = mapping.get(key) or mapping.get(_concept_slug(p))
            if pid is None:
                cand = _concept_id(topic, p)
                pid = cand if cand in valid else None
            if pid and pid != item["id"] and pid not in prereqs:
                prereqs.append(pid)
        out.append({"id": item["id"], "name": item["name"], "prerequisites": prereqs})

    return {"topic": _text(topic), "concepts": out}


def _ask_graph(topic):
    raw, model = _gemini_json(_GRAPH_PROMPT.format(topic=topic))
    graph = _normalize_graph(topic, raw)
    if graph is None:
        raise LLMUnavailable("Gemini returned an unusable concept graph")
    return graph, model


_FALLBACK_GRAPH = {
    "concepts": [
        {"id": "variables", "name": "Variables", "prerequisites": []},
        {"id": "data-types", "name": "Data types", "prerequisites": ["variables"]},
        {"id": "conditionals", "name": "Conditionals", "prerequisites": ["variables", "data-types"]},
        {"id": "loops", "name": "Loops", "prerequisites": ["variables", "conditionals"]},
        {"id": "functions", "name": "Functions", "prerequisites": ["variables", "data-types"]},
        {"id": "lists", "name": "Lists", "prerequisites": ["variables", "loops"]},
        {"id": "recursion", "name": "Recursion", "prerequisites": ["functions", "conditionals"]},
    ],
}


def _fallback_graph(topic):
    if _slug(topic) != "python-basics":
        return None
    return _normalize_graph(topic, json.loads(json.dumps(_FALLBACK_GRAPH)))


def generate_concept_graph(topic):
    """
    Return the prerequisite graph for a topic.

    Returns:
        {
          "topic": str,
          "concepts": [
              {"id": "sql-joins.keys", "name": "Keys", "prerequisites": []},
              ...
          ]
        }
    Every id is prefixed with the topic slug, so two topics never share a
    concept id (and therefore never share cached questions or memories).
    Every id in "prerequisites" is the id of another concept in the same list.
    """
    topic = _text(topic)
    if not topic:
        raise ValueError("topic must not be empty")

    filename = f"graph-{_slug(topic)}.json"
    cached = _read_cache(filename)
    if cached:
        graph = _normalize_graph(topic, cached.get("graph"))
        if graph:
            return graph

    if has_gemini():
        try:
            graph, model = _ask_graph(topic)
            _write_cache(filename, {"kind": "concept_graph", "topic": topic,
                                    "generated_by": "gemini", "model": model, "graph": graph})
            return graph
        except LLMUnavailable:
            pass

    fallback = _fallback_graph(topic)
    if fallback:
        return fallback

    raise LLMUnavailable(
        f"Gemini is not configured and there is no cached graph for '{topic}'. "
        "Set GEMINI_API_KEY in .env, or choose a cached demo topic: "
        + ", ".join(DEMO_TOPICS) + "."
    )


# ---------------------------------------------------------------------------
# 2. Questions
# ---------------------------------------------------------------------------

_QUESTIONS_PROMPT = """You write multiple-choice questions for a learning diagnostic.

Topic: {topic}
Concept: {name} (id {concept_id})
Difficulty: {difficulty} — {level}
Write {n} independent questions about this concept only.

Return a JSON array. Each item must be:
{{"id": "{concept_id}-{difficulty}-<number>",
  "question": "...",
  "options": ["...", "...", "...", "..."],
  "difficulty": {difficulty},
  "answer": "...",
  "explanation": "..."}}

Rules:
- Exactly 4 options. None may be empty or duplicated.
- "answer" must be copied exactly from one of the options.
- Exactly one option is correct. Distractors should reflect real misconceptions, not silly answers.
- No "All of the above" or "None of the above".
- The question must be answerable on its own, without code execution or an image.
- explanation is at most two sentences and says why the answer is right.
- Do not mention the answer letter. Do not repeat an earlier question.
- If the concept is a SQL join, use small concrete tables in the question text.
"""

_LEVELS = {
    1: "a first check for a beginner; test the core idea, not edge cases",
    2: "a harder re-test; test the same concept with a less obvious case or a common misconception",
}


def _display_name(concept_id):
    tail = str(concept_id).rsplit(".", 1)[-1]
    return tail.replace("-", " ").replace("_", " ").strip().title()


def _topic_of(concept_id):
    return str(concept_id).split(".", 1)[0].replace("-", " ").strip().title()


def _normalize_questions(concept_id, difficulty, raw):
    if isinstance(raw, dict):
        raw = raw.get("questions")
    if not isinstance(raw, list):
        return []

    out, used = [], set()
    for index, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            continue
        question = _text(item.get("question"))
        if not question:
            continue

        options, seen = [], set()
        for option in item.get("options") or []:
            option = _text(option, 240)
            if option and option.lower() not in seen:
                seen.add(option.lower())
                options.append(option)
        if len(options) != 4:
            continue

        answer = _text(item.get("answer"), 240)
        if answer not in options:
            match = [o for o in options if o.lower() == answer.lower()]
            if not match:
                continue
            answer = match[0]

        # The cache makes the ordering stable, so ids can be generated here.
        # The difficulty is part of the id so a re-test never reuses a
        # diagnostic id (agent.py would otherwise think it was already asked).
        qid = f"{concept_id}-{difficulty}-{index}"
        base, bump = qid, 2
        while qid in used:
            qid = f"{base}-{bump}"
            bump += 1
        used.add(qid)

        out.append({
            "id": qid,
            "concept_id": concept_id,
            "question": question,
            "options": options,
            "answer": answer,
            "difficulty": difficulty,
            "explanation": _text(item.get("explanation"), 300),
        })
    return out


def _ask_questions(concept_id, difficulty, n):
    prompt = _QUESTIONS_PROMPT.format(
        topic=_topic_of(concept_id),
        name=_display_name(concept_id),
        concept_id=concept_id,
        difficulty=difficulty,
        level=_LEVELS[difficulty],
        n=n,
    )
    raw, model = _gemini_json(prompt)
    questions = _normalize_questions(concept_id, difficulty, raw)
    if not questions:
        raise LLMUnavailable("Gemini returned no usable questions")
    return questions, model


def _q(concept_id, n, question, options, answer, why, difficulty=1):
    return {
        "id": f"{concept_id}-{difficulty}-{n}",
        "concept_id": concept_id,
        "question": question,
        "options": options,
        "answer": answer,
        "difficulty": difficulty,
        "explanation": why,
    }


_T = "python-basics."

_FALLBACK_BANK = {
    _T + "variables": [
        _q(_T + "variables", 1, "What is x after:  x = 5  then  x = x + 2 ?",
           ["5", "7", "2", "Error"], "7",
           "x starts at 5, then x + 2 = 7 is stored back into x."),
        _q(_T + "variables", 2, "a = 3, then b = a, then a = 10. What is b?",
           ["3", "10", "13", "Error"], "3",
           "b copied the value 3 when it was assigned. Changing a later does not change b.", 2),
    ],
    _T + "conditionals": [
        _q(_T + "conditionals", 1, "x = 4. What prints?  if x > 5: print('big')  else: print('small')",
           ["big", "small", "both", "nothing"], "small",
           "4 > 5 is False, so the else branch runs."),
        _q(_T + "conditionals", 2, "What does  3 > 2 and 2 > 5  evaluate to?",
           ["True", "False", "3", "Error"], "False",
           "'and' needs both sides True. 2 > 5 is False, so the whole thing is False.", 2),
    ],
    _T + "loops": [
        _q(_T + "loops", 1, "What does this print?  for i in range(3): print(i)",
           ["0 1 2", "1 2 3", "0 1 2 3", "Error"], "0 1 2",
           "range(3) gives 0, 1, 2. It starts at 0 and stops before 3."),
        _q(_T + "loops", 2, "How many times does  for i in range(5):  run its body?",
           ["4", "5", "6", "0"], "5",
           "range(5) produces 5 values: 0, 1, 2, 3, 4.", 2),
    ],
    _T + "functions": [
        _q(_T + "functions", 1, "def f(a): return a * 2    What does f(4) return?",
           ["4", "6", "8", "None"], "8",
           "The function doubles its input, so 4 * 2 = 8."),
        _q(_T + "functions", 2, "def g(a, b=3): return a + b    What does g(1) return?",
           ["1", "3", "4", "Error"], "4",
           "b was not given, so it uses its default value 3. 1 + 3 = 4.", 2),
    ],
    _T + "lists": [
        _q(_T + "lists", 1, "nums = [10, 20, 30]. What is nums[1]?",
           ["10", "20", "30", "Error"], "20",
           "List positions start at 0, so index 1 is the second item."),
        _q(_T + "lists", 2, "nums = [1, 2, 3], then nums.append(4). What is len(nums)?",
           ["3", "4", "5", "Error"], "4",
           "append adds one item to the end, so the list now has 4 items.", 2),
    ],
    _T + "recursion": [
        _q(_T + "recursion", 1, "def f(n): return 0 if n == 0 else n + f(n-1)    What is f(3)?",
           ["3", "6", "0", "Infinite loop"], "6",
           "f(3) = 3 + f(2) = 3 + 2 + f(1) = 3 + 2 + 1 + f(0) = 6."),
        _q(_T + "recursion", 2, "What is the base case in a recursive function?",
           ["The condition where it stops calling itself", "The very first call to the function",
            "A loop placed inside the function", "The type the function returns"],
           "The condition where it stops calling itself",
           "Without a base case the function would call itself forever.", 2),
    ],
}


def _fallback_questions(concept_id, difficulty):
    bank = _FALLBACK_BANK.get(concept_id, [])
    picked = [q for q in bank if q["difficulty"] == difficulty]
    return picked or list(bank)


def generate_questions(concept_id, difficulty=1, n=3):
    """
    Return up to n multiple-choice questions for one concept.

    Returns a list of:
        {
          "id": "sql-joins.inner-join-1",   # unique and stable
          "concept_id": "sql-joins.inner-join",
          "question": str,
          "options": [str, str, str, str],
          "answer": str,                    # exactly one of the options
          "difficulty": 1 or 2,
          "explanation": str                # short, why the answer is right
        }
    Results are cached per (concept_id, difficulty), so repeated calls return
    the same questions and ids.
    """
    concept_id = _text(concept_id)
    if not concept_id:
        return []
    try:
        difficulty = 2 if int(difficulty) >= 2 else 1
    except (TypeError, ValueError):
        difficulty = 1
    try:
        n = max(1, min(MAX_QUESTIONS, int(n)))
    except (TypeError, ValueError):
        n = 3

    filename = f"questions-{_slug(concept_id)}-d{difficulty}.json"
    cached = _read_cache(filename)
    if cached:
        questions = _normalize_questions(concept_id, difficulty, cached.get("questions"))
        if questions:
            return questions[:n]

    if has_gemini():
        try:
            questions, model = _ask_questions(concept_id, difficulty, max(5, n))
            _write_cache(filename, {"kind": "questions", "concept_id": concept_id,
                                    "difficulty": difficulty, "generated_by": "gemini",
                                    "model": model, "questions": questions})
            return questions[:n]
        except LLMUnavailable:
            pass

    return _fallback_questions(concept_id, difficulty)[:n]


# ---------------------------------------------------------------------------
# 3. Grading
# ---------------------------------------------------------------------------

def grade_answer(question, student_answer):
    """
    Grade one answer. Deliberately plain Python: no network, no model, the same
    verdict every time.

    Returns:
        {
          "correct": bool,
          "error_type": "none" | "misconception",
          "explanation": str
        }
    """
    answer = question.get("answer") if isinstance(question, dict) else None
    correct = answer is not None and student_answer == answer
    return {
        "correct": bool(correct),
        "error_type": "none" if correct else "misconception",
        "explanation": (question.get("explanation", "") if isinstance(question, dict) else ""),
    }


# ---------------------------------------------------------------------------
# 4. Explanations
# ---------------------------------------------------------------------------

_EXPLAIN_PROMPT = """You are a patient tutor. Explain one concept to a student who
just got it wrong, so they can fix the gap and try again.

Concept: {concept_name}
Why it is being explained now: {weak_reason}
{memory_block}
Write 3 to 5 short sentences, in plain language:
- say what the idea is and why it exists
- give one small, concrete example
- name the one mistake students usually make here and how to avoid it
- end with one tiny thing to try next
Do not use Markdown headings or bullet points. Do not mention that you are an AI.
"""


def _explain_filename(concept_name, weak_reason, memory_context):
    key = "\x1f".join([_norm(concept_name).lower(), _norm(weak_reason).lower(),
                       _norm(memory_context).lower()])
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return f"explain-{digest}.json"


def _ask_explanation(concept_name, weak_reason, memory_context):
    memory_block = ""
    if memory_context:
        memory_block = (
            "\nWhat we already know about this student (use it naturally; do not list it back):\n"
            f"{memory_context}\n"
            "- If a preferred language is given, write the explanation in that language but keep "
            "technical terms in English.\n"
            "- If a past misconception is given, address it directly.\n"
        )
    prompt = _EXPLAIN_PROMPT.format(
        concept_name=concept_name,
        weak_reason=weak_reason or "a weak spot found by the diagnostic",
        memory_block=memory_block,
    )
    text, model = _gemini_text(prompt)
    text = text.strip().strip('"').strip()
    if len(text) < 40:
        raise LLMUnavailable("Gemini returned an explanation that was too short")
    return text, model


def _fallback_explanation(concept_name, weak_reason, memory_context=""):
    """Use the committed demo explanation if there is one, else a generic guide."""
    for reason in (weak_reason, "root gap", ""):
        cached = _read_cache(_explain_filename(concept_name, reason, ""))
        if cached and isinstance(cached.get("explanation"), str) and cached["explanation"].strip():
            return cached["explanation"].strip()

    lead = f"Let's rebuild {concept_name} from the ground up. "
    if weak_reason and weak_reason.lower() not in ("root gap", ""):
        lead = f"You slipped here because of {weak_reason}. Let's rebuild {concept_name}. "
    text = (
        lead
        + f"First say in one sentence what {concept_name} is for. Then work through one small "
        "example slowly, and change one thing at a time to see what happens. Most mistakes here "
        "come from skipping that example and guessing from the name. Try one example now and "
        "explain each step out loud before you answer."
    )
    if memory_context and "misconception in" in memory_context.lower():
        text += " Pay special attention to the misconception you had before; say the correct rule out loud."
    return text


def explain_concept(concept_name, weak_reason="", memory_context=""):
    """
    Return a short, friendly explanation (a few sentences) that helps a student
    fix a gap in this concept. weak_reason says why it is being explained,
    for example "root gap" or "weak because of: Functions". memory_context is
    optional remembered context (preferred language, past misconceptions) and is
    part of the cache key, so different students get different explanations.

    Old two-argument calls keep working.
    """
    concept_name = _text(concept_name) or "this concept"
    weak_reason = _text(weak_reason)
    memory_context = _norm(memory_context)

    filename = _explain_filename(concept_name, weak_reason, memory_context)
    cached = _read_cache(filename)
    if cached and isinstance(cached.get("explanation"), str) and cached["explanation"].strip():
        return cached["explanation"].strip()

    if has_gemini():
        try:
            text, model = _ask_explanation(concept_name, weak_reason, memory_context)
            _write_cache(filename, {
                "kind": "explanation",
                "concept_name": concept_name,
                "weak_reason": weak_reason,
                "memory_context_sha256": (hashlib.sha256(memory_context.encode("utf-8")).hexdigest()
                                          if memory_context else ""),
                "generated_by": "gemini",
                "model": model,
                "explanation": text,
            })
            return text
        except LLMUnavailable:
            pass

    return _fallback_explanation(concept_name, weak_reason, memory_context)


# ---------------------------------------------------------------------------
# 5. Fact extraction (PS08 memory)
# ---------------------------------------------------------------------------

_EXTRACT_PROMPT = """You extract long-term facts from a student's own words.

Student note: "{text}"

Return a JSON array of facts, for example:
[{{"type": "goal", "key": "goal", "value": "campus placements"}},
 {{"type": "preference", "key": "language", "value": "Hindi"}}]

Rules:
- Only facts the student actually stated. Never guess or infer.
- type is "goal" or "preference".
- Use key "goal" for a goal and "language" for a preferred explanation language.
- Use key "format" for a preferred explanation style (for example "short examples").
- Keep value in the student's terms, short (under 100 characters).
- For a goal, use a short noun phrase: "I am preparing for campus placements" becomes
  "campus placements"; drop leading "I want to", "I am preparing for", "preparing for".
- Return [] if there is no clear long-term fact.
- Skip temporary talk (today, right now, this morning) and questions.
- Never extract sensitive details: health, religion, politics, money, ID numbers, address, phone.
- Do not invent facts, do not repeat the note, output JSON only.
"""

_KEY_ALIASES = {
    "preferred-language": "language",
    "learning-language": "language",
    "explanation-language": "language",
    "lang": "language",
    "explanation-format": "format",
    "learning-style": "format",
    "format-preference": "format",
    "style": "format",
    "career-goal": "goal",
    "target": "goal",
}
_ALLOWED_KEYS = {"goal": {"goal"}, "preference": {"language", "format"}}

_SENSITIVE = re.compile(
    r"\b(illness|disease|disorder|depress\w*|anxiety|medic\w*|hospital|therapy|"
    r"religion|religious|hindu|muslim|christian|sikh|islam|church|temple|mosque|caste|"
    r"politic\w*|election|party|salary|income|debt|loan|bank|credit card|"
    r"aadhaar|aadhar|passport|ssn|social security|id number|address|phone|mobile)\b"
    r"|[$₹€]\s*\d|\b\d{6,}\b",
    re.I,
)


def _fallback_facts(text):
    """Conservative facts from rules when Gemini is not configured or fails."""
    try:
        from .extract import _LANGUAGES, _rule_based_facts
        facts = _rule_based_facts(text)
    except Exception:
        return []

    if not any(f.get("key") == "language" for f in facts):
        names = "|".join(_LANGUAGES)
        match = (re.search(r"\b(?:in|into|using|with)\s+(?:simple\s+|easy\s+|plain\s+)?(" + names + r")\b", text, re.I)
                 or re.search(r"\b(" + names + r")\s+(?:works?|is)\s+(?:best|easiest)\b", text, re.I)
                 or re.search(r"\bmy\s+(?:preferred|first|native|main)\s+(?:language|tongue)\s+is\s+(" + names + r")\b", text, re.I))
        if match:
            facts.append({"type": "preference", "key": "language",
                          "value": match.group(1).capitalize()})

    cleaned = []
    for fact in facts:
        if fact.get("type") == "goal":
            # "crack campus placements and I like short examples"
            # should become the goal "crack campus placements".
            value = re.split(
                r"\s+and\s+(?:i\s+)?(?:like|prefer|want|need|love|enjoy|speak|understand)\b",
                fact.get("value", ""), maxsplit=1, flags=re.I,
            )[0].strip(" ,.")
            if not value:
                continue
            fact = {**fact, "value": value}
        cleaned.append(fact)
    return _normalize_facts(cleaned)


def _normalize_facts(raw):
    if isinstance(raw, dict):
        raw = raw.get("facts")
    if not isinstance(raw, list):
        return []

    out, seen = [], set()
    for fact in raw:
        if not isinstance(fact, dict):
            continue
        type_ = _text(fact.get("type")).lower()
        if type_ not in _ALLOWED_KEYS:
            continue
        key = _concept_slug(fact.get("key"))
        key = _KEY_ALIASES.get(key, key)
        if type_ == "goal":
            key = "goal"
        value = _text(fact.get("value"), 120)
        if type_ == "goal":
            value = re.sub(
                r"^(?:i\s+(?:want|need|plan|hope)\s+to\s+|i(?:'m| am)\s+(?:preparing|studying|training)\s+for\s+|preparing\s+for\s+)",
                "", value, flags=re.I,
            ).strip(" ,.")
        if key not in _ALLOWED_KEYS[type_] or not value or _SENSITIVE.search(value):
            continue
        marker = (type_, key, value.lower())
        if marker in seen:
            continue
        seen.add(marker)
        out.append({"type": type_, "key": key, "value": value})
    return out[:5]


def extract_facts(text):
    """
    Return [{"type": "goal"|"preference", "key": str, "value": str}, ...] from
    the student's own words. Returns [] when there is nothing long-term to keep.

    If Gemini is not configured or fails, falls back to conservative rules
    (goal / language / format only). Never raises for a model failure.
    """
    text = _norm(text)
    if not text:
        return []
    if not has_gemini():
        return _fallback_facts(text)
    try:
        raw, _ = _gemini_json(_EXTRACT_PROMPT.format(text=text.replace('"', "'")))
    except LLMUnavailable:
        return _fallback_facts(text)
    return _normalize_facts(raw)
