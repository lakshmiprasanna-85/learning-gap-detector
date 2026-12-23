# Learning Gap Detector

An AI agent that finds **why** a student is struggling, not just **what** they got wrong.
It walks wrong answers back through a prerequisite concept graph to the real root gap, teaches
only that gap, and remembers the student across sessions.

Built for the **LearningPanda National AI Agent Hackathon 2026** — problem statement **PS08:
Persistent and Portable Long-Term Memory for AI Agents**.

![tests](https://github.com/lakshmiprasanna-85/learning-gap-detector/actions/workflows/tests.yml/badge.svg)

**Submission packet:** [review document](docs/SUBMISSION.md) · [PDF](docs/LearningPanda_PS08_GapDetector.pdf)

## Screens

**Find the root gap, not just the score**

<img src="docs/screenshots/report.png" alt="Gap map showing FULL OUTER JOIN as the root gap" width="100%">

**Memory the student can inspect, share, export and delete**

<img src="docs/screenshots/memory.png" alt="My memory screen with explanation preferences, weak spots, misconceptions, planner and export" width="100%">

<details>
<summary>More screens: start, diagnostic, closed gap</summary>

<br>

<img src="docs/screenshots/start.png" alt="Start screen with the remembered explanation style and session" width="100%">

<img src="docs/screenshots/quiz.png" alt="Adaptive diagnostic question" width="100%">

<img src="docs/screenshots/final.png" alt="Re-test results with the gap closed" width="100%">

</details>

The screenshots use a fictional **Demo Student** and the committed SQL joins cache.

## The idea

Most quizzes tell you the score. This one tells you the cause.

1. **Probe** — the student picks a topic and answers a short, adaptive diagnostic.
2. **Detect** — a wrong answer sends the agent *backwards* through the prerequisite graph.
   A weak concept whose own prerequisites are solid is a **root gap**; a weak concept sitting on
   top of another weak one is only a symptom.
3. **Report** — a gap map shows what is solid, shaky, weak and untested, and points at the root.
4. **Close the loop** — a targeted explanation plus harder questions on the weak concepts, then a
   re-test that shows the gap closing. The re-test asks up to two questions per weak concept, so a
   student who has learned it can actually close the gap in the same session.

Memory makes the second session better than the first:

- weak concepts, root gaps and specific misconceptions are saved per student;
- the start page asks only for a name and an explanation style; sessions save weak concepts, misconceptions and a compact history line;
- an optional free-text style note goes through `extract_facts`, so the student can say what helps without filling a profile;
- the next session re-checks remembered root gaps **first**, so it finds them in fewer questions;
- a second agent, the **study planner**, can read only the memories the student shared with it;
- the student can edit, delete, export and import every memory item.

## PS08 requirements, one by one

| Requirement | Where it lives | What the judge can see |
| --- | --- | --- |
| Extract relevant facts | `agent/llm.py::extract_facts`, `agent/extract.py` | A finished session saves weak concepts, misconceptions and a history line. The optional free-text explanation-style note uses `extract_facts`; the UI does not ask for a personal profile. |
| Temporary vs long-term | `agent/extract.py`, `agent/memory.py` | “Today I am tired” is skipped; a misconception and a root gap are kept |
| Preferences, goals, history | `agent/memory.py` | Explanation style, weak spots, misconceptions and recent sessions; goals stay optional in the store |
| Task-based retrieval | `agent/retrieve.py` | Diagnosis, explanation and planning each get a different compact memory line |
| Contradictions and outdated facts | `MemoryStore.upsert`, `versions`, `refresh_staleness` | Changing a memory updates the same row; a guess cannot overwrite what the student stated; 30-day staleness |
| User-controlled modification and deletion | `app.py` memory screen | Edit, mark fixed, delete, delete everything, export, import |
| Sharing across agents | `shared_with`, `agent/planner.py` | **Share with study planner** builds a plan; unshared facts never reach it |
| Compact context | `agent/retrieve.py` | 46 tokens per request on the fixture, 99% smaller than raw JSON and 85% smaller than a compact dump |

## Why the memory is more than a transcript

- **Facts, not chat.** Each memory is one typed item (`weak_concept`, `misconception`, `goal`,
  `preference`, `history`) with a key, confidence, evidence count and version history.
- **Temporary context is skipped.** "Today I am tired" or "right now explain loops" is not memory.
- **Updates do not duplicate.** Saving the same fact again confirms it; changing it keeps the old
  value in `versions`. A fact the student *stated* is never overwritten by a guess.
- **Retrieval is scored.** Each request asks for a task (`diagnose`, `explain`, `plan`). Memories
  are ranked by task weight x concept relevance x recency x confidence, and only the top few become
  one compact line in the prompt.
- **Token budget is respected.** On our 29-memory evaluation fixture the retrieved line averages
  **46 tokens** per request, about **99% smaller** than pasting all memory as JSON and **85%**
  smaller than a compact dump. A student with no memory costs 0 tokens.
- **Freshness is managed.** Performance facts not confirmed for 30 days become `stale` (kept but
  discounted); stale facts older than 180 days are forgotten.
- **Privacy is enforced at extraction.** Sensitive details (health, religion, politics, money,
  ID numbers, address, phone) are dropped before a fact is ever saved.

## How it fits together

```mermaid
flowchart LR
    A[Student answers<br/>and notes] --> B[Extract facts]
    B --> C[(One JSON file<br/>per student)]
    C --> D[Scored retrieval<br/>task x concept x recency]
    D --> E[One compact<br/>memory line]
    E --> F[Gemini explanation<br/>and questions]
    C --> G[Study planner<br/>second agent]
    C --> H[Export / import<br/>another device]
```

## The Gemini layer

`agent/llm.py` is the only file that talks to a model. It implements:

| Function | What it returns |
| --- | --- |
| `generate_concept_graph(topic)` | 5–8 concepts with topic-prefixed ids and valid prerequisites |
| `generate_questions(concept_id, difficulty, n)` | stable multiple-choice questions with stable ids |
| `grade_answer(question, student_answer)` | plain-Python grading, no network |
| `explain_concept(concept_name, weak_reason, memory_context)` | a short targeted explanation |
| `extract_facts(text)` | `goal` / `language` / `format` facts from the student's own words |

Design choices that make the demo reliable:

- **Concept ids carry the topic.** `SQL joins` + `inner-join` becomes `sql-joins.inner-join`, so two
  topics that both contain "functions" never share questions or memories.
- **Cache first.** Every validated model answer is saved as JSON in `data/cache/`. The next call
  reads the file, so the same concept always returns the same ids and the same questions — even
  after the free-tier quota is gone.
- **Validate everything.** Options must be four unique strings, the answer must be one of them, the
  graph must use only ids that exist, and JSON may arrive inside a code fence. A bad model reply is
  repaired or dropped; it never crashes the quiz.
- **Graceful failure.** If Gemini is unavailable and there is no cache, demo topics still work from
  the committed cache, then from a small built-in Python set. Grading always works offline.
  Fact extraction falls back to conservative rules, and the rules still split a goal from a
  language preference when the student states one.
- **Memory context is part of the explanation cache key.** Two students with different remembered
  language or misconceptions get different explanations, and the cached file stores only a hash of
  the memory line, never the student's text.
- **Fact extraction refuses to guess.** It returns only what the student said, maps useful keys to
  `goal` and `language`, and filters sensitive details.
- **Free-tier friendly.** Each call gets one short retry on a 429/503, a bounded output size, and a
  fallback from `gemini-3.5-flash-lite` to `gemini-3.5-flash` to `gemini-3.8-flash`.

### Check your Gemini key

After putting the key in `.env`, run the live check:

```bash
python scripts/check_gemini.py          # ~4 small calls: graph, questions, grade, explain, facts
python scripts/check_gemini.py --quick  # one tiny call
```

It prints the model that answered, verifies the privacy filter, and uses a temporary cache so the
committed demo cache is never changed. If it fails, it prints the three usual fixes (new key,
quota wait, another model).

## Demo topics (cache committed)

`Python basics`, `SQL joins` and `Photosynthesis` ship with hand-written graphs, 88 questions and
22 explanations under `data/cache/`. The demo therefore records correctly with no network at all.
If the free quota runs out while recording, stay on these three topics.

## Setup

Requires Python 3.10+.

```bash
git clone <repo-url>
cd learning-gap-detector
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then paste your Gemini API key into .env
python -m streamlit run app.py
```

Get a free key from Google AI Studio (<https://aistudio.google.com>). `.env` is ignored by git.
Without a key, the three cached demo topics still work; any other topic needs a key.

Optional environment variables:

- `GEMINI_MODEL` — override the model (default tries `gemini-3.5-flash-lite`, then
  `gemini-3.5-flash`, then `gemini-3.8-flash`).

### Deploy

The app is a single Streamlit entry point, `app.py`.

- **Streamlit Community Cloud:** set the main file to `app.py` and add
  `GEMINI_API_KEY` in the app's **Secrets**. The code also reads `.streamlit/secrets.toml`
  locally, which is ignored by git.
- **Any container or VM:** `python -m streamlit run app.py --server.port 8501 --server.headless true`.

Memory is stored as local JSON files. On an ephemeral host, use **Download my memory** and
**Upload** to move a student between devices.

## Project structure

```
app.py                 # Streamlit UI: start, quiz, gap map, re-test, memory screens
agent/
  agent.py             # adaptive diagnostic, root-gap detection, re-test
  llm.py               # Gemini calls, JSON validation, cache, offline fallbacks, fact extraction
  mastery.py           # mastery score and status per concept
  memory.py            # persistent memory store (one JSON file per student)
  extract.py           # turns a session or a note into long-term facts
  retrieve.py          # scored retrieval and compact prompt context
  planner.py           # second agent (study planner) with shared-memory access only
  storage.py           # finished sessions
data/cache/            # committed JSON cache for the three demo topics
docs/screenshots/      # the images above
scripts/
  check_gemini.py      # live key and LLM-layer check
tests/
  test_llm.py          # offline tests for the Gemini layer (20 tests)
  evaluate_memory.py   # memory evaluation (PS08)
DEMO.md                # 2-minute demo script, PS08 map and judge Q&A
```

## Tests

```bash
python -m unittest tests.test_llm -v     # offline, no key needed
python tests/evaluate_memory.py          # memory evaluation, 0 hard failures expected
python scripts/check_gemini.py           # live check; needs a key
```

## Evaluation

`tests/evaluate_memory.py` measures the things PS08 is judged on:

| What | Result |
| --- | --- |
| Retrieval precision / recall | **98% / 98%** (baseline “give the model everything”: 15% precision) |
| Fact-extraction precision / recall | **100% / 89%** on the pure rule fallback |
| Updates, deletes, sharing, portability | every hard check passes |
| 10-session long-term consistency | memory matches the true gaps after every session |
| Personalization, same gaps as last time | **3.38 → 1.50** questions to reach every root gap |
| Personalization, gaps changed | 2.33 → 3.17 (old roots are checked first, so a changed gap costs about one extra question) |
| Memory tokens per request | **46** on average (12–75); **0** for a new student |
| Token savings | **99%** vs raw JSON, **85%** vs a compact dump |

Memory changes the *order*, not the stopping rule: the root gap is asked much sooner, while the
whole diagnostic is about 0.4 questions longer because the top concept is still checked. That is a
deliberate trade: spend one extra question to reach the cause earlier.

The fixture, labels and simulated student are written by the team. The script says so on every run.
It tests the design, not real students.

## Privacy and data

- `data/memory/` holds one JSON file per student and is **ignored by git**.
- `data/sessions.json` holds finished sessions and is **ignored by git**.
- `.env` and `.streamlit/secrets.toml` are **ignored by git**.
- There is no analytics, no account and no server-side student database.
- Sensitive details are filtered before a fact is saved.
- The student can edit, delete, export, import or wipe everything from **My memory**.

## Demo script and judge guide

See **[DEMO.md](DEMO.md)** for the 2-minute recording script, the PS08 capability map, the
evaluation numbers, fallback plans if the API quota is gone, and the judge Q&A.

## Team

- Lakshmi Prasanna Kolli
- Abhinav Shukla

## AI tools used

AI coding tools were used in this project, as the hackathon rules require us to declare.

- **Claude (Anthropic)** was used by Lakshmi Prasanna to help build the agent core, the Streamlit interface, the long-term memory layer, the study planner and the memory evaluation script. She directed the work, ran and tested everything on her own machine, and reviewed each change before merging.
- **OpenHands** (an AI coding agent) was used by Abhinav Shukla to help build the Gemini layer (`agent/llm.py`), its tests and the submission documents.

All code was written during the hackathon window. The ideas, the design choices and the final decisions were made by the two of us.

Build window: 18–25 Dec 2026.
