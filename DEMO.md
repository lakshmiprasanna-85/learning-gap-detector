# Demo script and judge guide

This is the 2-minute story we tell, the PS08 requirement map, and the answers to
the questions judges usually ask.

## One-line pitch

> Most quizzes tell a student they got it wrong. Gap Detector finds the earlier
> concept the mistake depends on, teaches only that gap, and remembers the
> student’s goal, language and misconceptions so the next session starts smarter.

## Before recording (5 minutes)

- [ ] Put the key in `.env` as `GEMINI_API_KEY=...` and run
      `python scripts/check_gemini.py`. It checks every function with a live call
      and prints the model that answered.
- [ ] Clear old demo data: `rm -rf data/memory data/sessions.json`.
- [ ] Start the app: `python -m streamlit run app.py`.
- [ ] Browser at 100% zoom, light theme, one window, no other tabs.
- [ ] Use a fictional student name (`Demo Student`).
- [ ] If the Gemini quota is already gone, use only the three cached topics:
      **Python basics**, **SQL joins**, **Photosynthesis**. The quiz, grading,
      gap map, re-test and memory still work with no network.

## The 2-minute script

The official submission format is a 2-minute demo video plus the GitHub link.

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

### Optional second-session proof (separate take)

The 2-minute flow above closes the gap, so the next session has nothing weak to
re-check. If a judge asks to see prioritisation live, record this as a separate
short take:

1. Answer a deep concept wrong, then go **Back** to the start **without** running
   the re-test.
2. Start the same topic again.
3. The remembered weak concept is asked first, before the normal “hardest concept
   first” order.

## PS08 requirement map

| PS08 capability | Where it lives | What to show |
| --- | --- | --- |
| Extract relevant facts from conversations | `agent/llm.py::extract_facts`, `agent/extract.py` | A finished session saves weak concepts, misconceptions and a history line. The optional free-text explanation-style note calls `extract_facts`; no personal profile is required. |
| Distinguish temporary from long-term | `agent/extract.py` filters temporary talk; `agent/memory.py` types | “Today I am tired” is not saved; a misconception and a root gap are kept |
| Maintain preferences, goals and interaction history | `agent/memory.py` (`goal`, `preference`, `history`) | Explanation style, weak spots, misconceptions and recent sessions; goals stay optional in the store |
| Retrieve memories based on the current task | `agent/retrieve.py` (`build_context`, `priority_concepts`) | A diagnosis, an explanation and a plan each get a different compact memory line |
| Resolve contradictory or outdated information | `MemoryStore.upsert`, `versions`, `refresh_staleness` | Changing a memory updates the same row; a guess cannot overwrite what the student stated; 30-day staleness |
| User-controlled modification and deletion | `app.py` memory screen | Edit, mark fixed, delete, delete everything, export, import |
| Share authorized memory across agents | `shared_with`, `agent/planner.py` | **Share with study planner** toggle builds a plan; unshared facts never reach it |
| Compact context representations | `agent/retrieve.py` compact line | 46 tokens per request on the fixture, 99% smaller than raw JSON and 85% smaller than a compact dump |

## Evaluation numbers (reproduce with `python tests/evaluate_memory.py`)

| Metric | Result |
| --- | --- |
| Memory retrieval precision / recall | 98% / 98% |
| Baseline “give the model everything” precision | 15% |
| Fact-extraction precision / recall (pure rules) | 100% / 89% |
| Memory updates and deletions | all hard checks pass |
| Long-term consistency over 10 sessions | memory matches the true gaps after every session |
| Personalization, same gaps as last time | questions to reach every root gap: **3.38 → 1.50** (better for 7 of 8 students) |
| Personalization, gaps changed | 2.33 → 3.17 (the trade-off: old roots are checked first, so a changed gap costs about one extra question) |
| Prompt memory size | 46 tokens on average, 12–75 range; 0 for a new student |
| Token savings | 99% vs raw JSON, 85% vs a compact dump |

The fixture, labels and simulated student are written by the team. The script says
this on every run. It tests the design, not real students. Memory changes the order,
not the stopping rule: the root gap is reached sooner, while the full diagnostic is
about 0.4 questions longer because the top concept is still checked.

## If Gemini fails during the demo

- The three demo topics already have committed graphs, questions and explanations.
  Do not switch to a new topic.
- Grading is plain Python and always works.
- If an explanation cache misses, the app falls back to a curated explanation for
  the demo topic. That fallback is not personalised, so do not claim it is; the
  quiz still never crashes.
- Say: “The demo is running from a committed cache so the recording is reproducible.
  A live key is used for new topics and for memory-personalised explanations.”

## Judge Q&A

**Is this just a chat transcript?**
No. A transcript grows without limit and cannot be ranked. Here each item is typed,
has a key, confidence, evidence count, status and version history. Retrieval scores
items by task, concept, recency and confidence, then sends one short line.

**How is the root gap different from the weakest concept?**
A weak concept whose prerequisites are solid is a root. A weak concept that sits on
another weak concept is a symptom. The report separates the two, so the student
studies the cause, not the last wrong answer.

**What happens when the underlying model changes?**
Memory is plain JSON and the prompt context is plain text. Nothing in the store
depends on Gemini. The study planner is a second agent reading the same store, which
is the multi-agent case in PS08.

**What about privacy?**
Memory is one local JSON file per student. Sensitive details are dropped before a
fact is saved. The student can edit or delete anything, export it, import it, or wipe
it. No student data is sent anywhere except the text needed for an LLM call.

**Why should this win?**
It solves the stated problem end to end: extraction, long-term filtering, retrieval,
updates, forgetting, user control, sharing and token efficiency, with a working UI
and a reproducible evaluation. The idea is also specific: memory is used to find the
*root cause* of a learning gap, not to make chat feel personal.

## Submission checklist

- [x] Public repository with this README and screenshots
- [x] 2-minute demo video using the script above (`LearningPanda_PS08_Demo.mp4`, draft voiceover; replace with your own if preferred)
- [x] Both team members named in the README
- [x] `.env` and student data not committed
- [ ] PR merged into `main`
- [x] `python -m unittest tests.test_llm -v` passes
- [x] `python tests/evaluate_memory.py` passes all hard checks
