# Gap Detector

## Persistent, inspectable long-term memory for a learning agent

**Team:** Abhinav Shukla and Lakshmi Prasanna Kolli  
**Track:** PS08 — Persistent and Portable Long-Term Memory for AI Agents  
**Repository:** <https://github.com/lakshmiprasanna-85/learning-gap-detector>  
**Pull request:** <https://github.com/lakshmiprasanna-85/learning-gap-detector/pull/5>  
**Demo:** 2-minute video, recorded from `DEMO.md`

> A score tells a student what went wrong. Gap Detector tells them why,
> remembers it, and starts the next session smarter.

## The problem

Most practice quizzes stop at a score. A wrong answer is treated as one isolated
mistake, so the next session starts from zero and asks the same random questions.

Gap Detector treats a wrong answer as a **symptom**. It walks backwards through
the prerequisite graph until it finds the **root gap**, teaches that gap, and
re-tests only what was weak. It also remembers the student across sessions:
weak concepts, misconceptions and a compact session history are saved as
portable JSON. The next session reads that memory before the first question.

The app asks only for a **name** and an optional **explanation style**. It does
not ask for a personal profile, a goal or a language. Memory comes from what the
student actually does in the quiz, plus the style they choose.

## What the student sees

1. **Name and explanation style** — the name keys the memory; the style is an optional preference (Short, Step by step, Examples first). Nothing personal is requested.
2. **Probe** — pick a topic and answer a short adaptive diagnostic.
3. **Detect** — a wrong answer sends the agent backwards through the
   prerequisite graph. A weak concept whose own prerequisites are solid is a
   **root gap**; a weak concept sitting on another weak one is only a symptom.
4. **Report** — a gap map shows solid, shaky, weak and untested concepts and
   points at the root gap.
5. **Close the loop** — a targeted explanation plus harder questions on the weak
   concepts, then a re-test. The re-test asks up to two questions per weak
   concept and stops once the concept is solid, so a gap can actually close in
   the same session.
6. **Remember** — the next session re-checks remembered root gaps first. The
   study planner, a second agent, can read only the memories the student shares
   with it. The student can edit, delete, export and import every memory item.

## PS08: requirement by requirement

| PS08 capability | Where it lives | What the judge can see |
| --- | --- | --- |
| Extract relevant facts | `agent/llm.py::extract_facts`, `agent/extract.py` | A finished session saves weak concepts, misconceptions and a history line. The optional free-text explanation-style note uses `extract_facts`; no personal profile is required. |
| Temporary vs long-term | `agent/extract.py`, `agent/memory.py` | “Today I am tired” is skipped; a misconception and a root gap are kept. |
| Preferences, goals and history | `agent/memory.py` | Explanation style, weak spots, misconceptions and recent sessions; goals stay optional in the store. |
| Task-based retrieval | `agent/retrieve.py` | Diagnosis, explanation and planning each get a different compact memory line. |
| Contradictions and outdated facts | `MemoryStore.upsert`, `versions`, `refresh_staleness` | A later memory updates the same row; a guess cannot overwrite a stated fact; 30-day staleness is visible. |
| User-controlled modification and deletion | `app.py` memory screen | Edit, mark fixed, delete, delete everything, export, import. |
| Sharing across agents | `shared_with`, `agent/planner.py` | **Share with study planner** builds a plan; unshared memories never reach it. |
| Compact context | `agent/retrieve.py` | 46 tokens per request on the fixture: 99% smaller than raw JSON and 85% smaller than a compact dump. |

## The Gemini layer

The API layer is in `agent/llm.py` and `scripts/check_gemini.py`.

| Function | What it does |
| --- | --- |
| `generate_concept_graph(topic)` | Builds a prerequisite DAG. Every concept id is prefixed with the topic slug (`sql-joins.inner-join`), so two topics never share cached questions. |
| `generate_questions(concept_id, difficulty, n)` | Generates four unique options, keeps the answer inside the options, and caches by concept + difficulty so the same questions and ids come back every call. |
| `grade_answer(question, student_answer)` | Plain-Python comparison. No network, no model, no surprise. |
| `explain_concept(concept_name, weak_reason="", memory_context="")` | Uses the remembered weak spot and the student’s explanation style when supplied. The memory context is part of the cache key. Two-argument calls still work. |
| `extract_facts(text)` | Returns `[{"type": "goal"|"preference", "key": str, "value": str}]` from the student’s own words. Only stated facts, no guesses, sensitive details filtered. |

The default model chain is `gemini-3.5-flash-lite` → `gemini-3.5-flash` →
`gemini-3.8-flash`. The layer reads the key from `GEMINI_API_KEY`,
`GOOGLE_API_KEY`, `GOOGLE_GENAI_API_KEY`, `.env`, or
`.streamlit/secrets.toml`. It retries once on 429/503, bounds output size, and
falls back to rule-based extraction and explanations when Gemini is unavailable.

**Live check:** all five functions passed with `gemini-3.5-flash-lite` on
23 Dec 2026: a 7-concept graph, generated questions, grading, an explanation,
fact extraction, and the privacy filter.

## Memory design

- **One JSON file per student** under `data/memory/` (ignored by git). Student
  data is never committed.
- **Typed items**: `weak_concept`, `misconception`, `history`, and optional
  `goal` / `preference`.
- **Provenance**: each item records whether the student stated it or the agent
  noticed it, plus a confidence and a version history.
- **Staleness**: items not seen for 30 days are marked stale and re-checked.
- **Portability**: the memory screen exports a single JSON file and imports it
  on another device or browser, with merge or replace.
- **Sharing**: only items toggled **Share with study planner** reach the second
  agent. The planner never sees the rest.
- **Question cache**: `data/cache/` contains 44 question files (88 questions),
  22 explanation files and 3 concept graphs for Python basics, SQL joins and
  Photosynthesis. The demo works even when the free Gemini quota is exhausted.

## Evaluation

| Check | Result |
| --- | --- |
| Offline unit tests | **20 / 20 pass** |
| Retrieval precision / recall | **98% / 98%** |
| Fact extraction precision / recall | **100% / 89%** |
| Hard evaluation failures | **0** |
| Root gap reached in | **1.50 questions** instead of 3.38 (memory-guided priority) |
| Re-test | up to 2 questions per weak concept; demo shows **1 of 1 gaps closed** |
| Context size | **46 tokens** per request; 99% smaller than raw JSON, 85% smaller than a compact dump |
| Live Gemini check | **all five functions passed** with `gemini-3.5-flash-lite` |

Run the checks:

```bash
python -m unittest tests.test_llm -v
python tests/evaluate_memory.py
python scripts/check_gemini.py        # needs a key
```

## The 2-minute demo

| Time | Screen | What you do | What you say |
| --- | --- | --- | --- |
| 0:00–0:10 | Start | Point at the headline. | “A score tells you what went wrong, not why. Gap Detector walks the mistake back to the concept it depends on.” |
| 0:10–0:25 | Start | Type `Demo Student`. Choose **How I like explanations → Step by step**. Point at **What I remember → Preferences**. | “This is a preference, not a profile. I ask only for a name and how you like explanations; after the quiz, the weak spot and misconception are saved.” |
| 0:25–0:50 | Diagnostic | Click **SQL joins**, then **Start diagnostic**. Answer 3–4 questions. Get one wrong on purpose. | “The quiz is adaptive. A wrong answer is a symptom, so the agent walks back through the prerequisites instead of showing another random question.” |
| 0:50–1:10 | Gap map | Point at **root gap** versus the weak concept that depends on it. Read the short explanation. | “This is the root gap. The other weak concept is downstream. The explanation uses the remembered mistake and the student’s own explanation style.” |
| 1:10–1:25 | My memory | Show **Preferences**, **Weak spots**, **Misconceptions**, **Past sessions**. Switch on **Share with study planner** for the explanation style and the weak spot. Point at the plan. | “Every memory is typed, editable and deletable. The planner gets the weak spot and the explanation style because I shared them; everything else stays invisible.” |
| 1:25–1:50 | Practice / Re-test | Click **Back**, then **Practice my gaps**. Answer the two harder questions. Point at **1 of 1 gaps closed** and `Weak → Solid`. | “We re-teach the gap, then re-test only what was weak. Two questions per gap, so the loop actually closes.” |
| 1:50–2:00 | Start again | Click **Start a new session**. Point at the remembered explanation style, the weak spot, the recent session and the closed gap. | “The next session reads this file before the first question. In our evaluation the root gap is reached in 1.50 questions instead of 3.38. The cache makes the demo quota-proof.” |

Close with: “Memory is the product, not a feature bolted on. It is portable JSON,
model-agnostic, and the student can inspect and delete all of it.”

## Screenshots

![Start screen with the remembered session and fixed gap](screenshots/start.png)

*The start screen after a re-test: explanation style, last session and the fixed gap, with no personal profile box.*

![Adaptive diagnostic](screenshots/quiz.png)

*The adaptive diagnostic. A wrong answer moves the agent backwards.*

![Root gap report](screenshots/report.png)

*The gap map points at FULL OUTER JOIN as the root gap, not just the wrong answer.*

![My memory](screenshots/memory.png)

*Preferences, weak spots, misconceptions and past sessions the student can inspect, share, export and delete.*

![Re-test result](screenshots/final.png)

*The re-test closes 1 of 1 gaps. The next session starts from this memory.*

## Run it locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=your_key" > .env
streamlit run app.py
```

The three demo topics read `data/cache/`, so the demo works without a key.
Without a key, new topics use the conservative rule-based fallback.

## Judge Q&A

**Why is there no “about me” box?**  
A profile box asks students to describe themselves, which is easy to get wrong
and collects personal detail the agent does not need. This version asks only for a
name and an explanation style. The optional free-text style note calls
`extract_facts`; it extracts a study preference, not personal details. The rest of
the memory comes from what the student actually did: the weak concept, the exact
misconception, and the session result.

**How is the memory portable?**  
One JSON file per student. The memory screen imports and exports it, with merge
or replace. The file is not tied to Gemini or Streamlit.

**How do you stop stale or contradictory memories?**  
Every item has a version history. A newer observation updates the same row, a
guess cannot overwrite a stated fact, and items not seen for 30 days are marked
stale and re-checked.

**Does it work without Gemini?**  
Yes. The three demo topics are cached, and every Gemini function has a
conservative rule-based fallback. The demo is quota-proof.

**What is the second agent?**  
The study planner. It reads only the memories the student shares with it. The
sharing boundary is enforced in the memory store, not just hidden in the UI.

**What did each team member own?**  
Abhinav: the Gemini/API layer, cache, tests, and the evaluation harness.  
Lakshmi: the Streamlit UI, memory screens, study planner and submission polish.

## Submission checklist

- [x] Public repository and open PR #5
- [x] CI workflow `offline-tests` green
- [x] 20 offline tests pass
- [x] Evaluation has 0 hard failures
- [x] Three demo topics cached
- [x] Screenshots regenerated from the current UI
- [x] Demo video generated (`LearningPanda_PS08_Demo.mp4`, draft voiceover; `LearningPanda_PS08_Demo.srt` included)
- [ ] Submit the GitHub link and the video
- [ ] Rotate the Gemini key and revoke the GitHub token after submission

No API key or student data is committed.
