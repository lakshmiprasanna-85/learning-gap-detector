# Learning Gap Detector

An AI agent that finds *why* a student is struggling, not just *what* they got wrong.

Built for the LearningPanda National AI Agents Hackathon 2026.

## What it does

1. **Probe**: the student picks a topic and answers a short, adaptive set of diagnostic questions.
2. **Detect**: the agent traces wrong answers back through a prerequisite concept graph to find the root gap.
3. **Report**: a gap map shows what is solid, what is shaky, and what is causing it.
4. **Close the loop**: targeted explanations and practice for only the weak concepts, then a re-test to confirm the gap closed.

## Tech stack (all free)

- Python 3.10+
- Streamlit (UI)
- Google Gemini API, free tier (LLM)
- SQLite or JSON (storage)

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

Get a free API key from Google AI Studio (aistudio.google.com).

## Project structure

```
app.py              # Streamlit UI
agent/
  concept_graph.py  # generates and stores prerequisite graph per topic
  questions.py      # question generation and adaptive selection
  grading.py        # answer grading and error classification
  mastery.py        # mastery score tracking per concept
data/               # cached graphs and session data
```

## Team

- Lakshmi Prasanna
- Abhinav

## Status

Work in progress (build window: 18-25 Dec 2026).
