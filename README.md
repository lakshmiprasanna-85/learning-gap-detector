# Learning Gap Detector

An AI agent that finds **why** a student is struggling, not just **what** they got wrong.
It walks wrong answers back through a prerequisite concept graph to the real root gap, teaches
only that gap, and remembers the student across sessions.

Built for the **LearningPanda National AI Agent Hackathon 2026** — problem statement **PS08:
Persistent and Portable Long-Term Memory for AI Agents**.

## The idea

Most quizzes tell you the score. This one tells you the cause.

1. **Probe** — the student picks a topic and answers a short, adaptive diagnostic.
2. **Detect** — a wrong answer sends the agent *backwards* through the prerequisite graph.
   A weak concept whose own prerequisites are solid is a **root gap**; a weak concept sitting on
   top of another weak one is only a symptom.
3. **Report** — a gap map shows what is solid, shaky, weak and untested, and points at the root.
4. **Close the loop** — a targeted explanation plus harder questions on the weak concepts, then a
   re-test that shows the gap closing.

Memory makes the second session better than the first:

- weak concepts, root gaps and specific misconceptions are saved per student;
- a goal and a preferred language or explanation format are kept from what the student says;
- the next session re-checks remembered root gaps **first**, so it finds them in fewer questions;
- a second agent, the **study planner**, can read only the memories the student shared with it;
- the student can edit, delete, export and import every memory item.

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

The full memory evaluation is in `tests/evaluate_memory.py`:

```bash
python tests/evaluate_memory.py
```

It measures retrieval precision/recall, update and delete accuracy, sharing rules, export/import,
fact-extraction precision/recall, 10-session long-term consistency, personalization and token
efficiency. On the committed fixture it reports retrieval precision **98%**, recall **98%**, and
extraction precision **100%**, recall **89%**. The fixture and labels are self-written, so this
tests the design, not real students — the script says so on every run.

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
- **Memory context is part of the explanation cache key.** Two students with different remembered
  language or misconceptions get different explanations, and the cached file stores only a hash of
  the memory line, never the student's text.
- **Fact extraction refuses to guess.** It returns only what the student said, maps useful keys to
  `goal` and `language`, and filters sensitive details.

## Demo topics (cache committed)

`Python basics`, `SQL joins` and `Photosynthesis` ship with hand-written graphs, 88 questions and
22 explanations under `data/cache/`. The demo therefore records correctly with no network at all.

## Setup

```bash
git clone <repo-url>
cd learning-gap-detector
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then paste your Gemini API key into .env
streamlit run app.py
```

Get a free key from Google AI Studio (<https://aistudio.google.com>). `.env` is ignored by git.
Without a key, the three cached demo topics still work; any other topic needs a key.

Optional environment variables:

- `GEMINI_MODEL` — override the model (default tries `gemini-2.5-flash`, then `gemini-2.0-flash`).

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
tests/
  test_llm.py          # offline tests for the Gemini layer
  evaluate_memory.py   # memory evaluation (PS08)
```

## Tests

```bash
python -m unittest tests.test_llm -v     # offline, no key needed
python tests/evaluate_memory.py          # memory evaluation
```

## Team

- Lakshmi Prasanna
- Abhinav

Build window: 18–25 Dec 2026.
