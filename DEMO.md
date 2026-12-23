# Demo script and judge guide

This is the 3-minute story we tell, the PS08 requirement map, and the answers to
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

## The 3-minute script

| Time | Screen | What you do | What you say |
| --- | --- | --- | --- |
| 0:00–0:15 | Start | Point at the headline. | “A score tells you what went wrong. It does not tell you why. Gap Detector walks the mistake back to the concept it depends on.” |
| 0:15–0:35 | Start | Type `Demo Student`. In **About you**, type: `I want to crack Amazon placements and I like explanations in Telugu.` Click **Remember this**. Point at **What I remember**. | “This is long-term memory, not chat history. It keeps the goal and the language, and it would skip temporary talk like ‘I am tired today’.” |
| 0:35–0:50 | Start | Click **SQL joins**, then **Start diagnostic**. | “The diagnostic is adaptive. It starts at the hardest concept and only walks backwards when an answer is wrong.” |
| 0:50–1:20 | Diagnostic | Answer 3–5 questions. Get at least one wrong (for example a LEFT JOIN question). Show the mastery list changing. | “A wrong answer is a symptom. Watch the agent go back through the prerequisites instead of showing another random quiz.” |
| 1:20–1:50 | Gap map | Point at **root gap** versus the weak concept that depends on it. Read the short explanation. | “This is the root gap. The other weak concept is only downstream. The explanation uses the remembered language and the specific mistake.” |
| 1:50–2:15 | My memory | Show **Weak spots**, **Misconceptions**, **About you**. Click **Share with study planner** on the weak spot. Point at the planner plan. Then show **Download my memory**. | “Every memory is typed, editable and deletable. A second agent, the study planner, only sees what the student shares. The file can move to another device.” |
| 2:15–2:40 | Practice / Re-test | Click **Back**, then **Practice my gaps**. Answer the two harder questions and finish the re-test. Point at **1 of 1 gaps closed** and `Weak → Solid`. | “We do not stop at diagnosis. We re-teach the gap, then re-test only what was weak. Two questions per gap, so the loop actually closes.” |
| 2:40–3:00 | Start again | Click **Start a new session**. Point at the remembered goal and language, the recent session and the closed gap. | “The next session reads this file before the first question. Our evaluation cuts the questions needed to reach every root gap from 3.38 to 1.50. Graphs and questions come from the committed cache, so the demo does not depend on quota.” |

Close with: “Memory is the product, not a feature bolted on. It is portable JSON,
model-agnostic, and the student can inspect and delete all of it.”

### Optional second-session proof (separate take)

The 3-minute flow above closes the gap, so the next session has nothing weak to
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
| Extract relevant facts from conversations | `agent/llm.py::extract_facts`, `agent/extract.py` | The **About you** box saves goal and language; a finished session saves weak concepts, misconceptions and a history line |
| Distinguish temporary from long-term | `agent/extract.py` filters temporary talk; `agent/memory.py` types | “Today I am tired” is not saved; a goal or a misconception is |
| Maintain preferences, goals and interaction history | `agent/memory.py` (`goal`, `preference`, `history`) | **My memory** sections, study planner header, recent sessions |
| Retrieve memories based on the current task | `agent/retrieve.py` (`build_context`, `priority_concepts`) | A diagnosis, an explanation and a plan each get a different compact memory line |
| Resolve contradictory or outdated information | `MemoryStore.upsert`, `versions`, `refresh_staleness` | Changing the goal updates the same row; a guess cannot overwrite what the student stated; 30-day staleness |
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
about 0.3 questions longer because the top concept is still checked.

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

- [ ] Public repository with this README and screenshots
- [ ] 2–3 minute demo video using the script above
- [ ] Both team members named in the README
- [ ] `.env` and student data not committed
- [ ] PR merged into `main`
- [ ] `python -m unittest tests.test_llm -v` passes
- [ ] `python tests/evaluate_memory.py` passes all hard checks
