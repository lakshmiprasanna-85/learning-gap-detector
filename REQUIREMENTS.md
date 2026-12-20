# Project Requirements: Learning Gap Detector

## Hackathon deliverables (deadline: 25 Dec 2026)

- Public GitHub repo
- 2-3 minute demo video

## What each of us needs

- Python 3.10 or newer
- Git and a GitHub account (added as collaborator on the repo)
- A free Gemini API key from Google AI Studio (each person gets their own; never commit it)
- VS Code or any editor

## Install

```bash
pip install -r requirements.txt
```

Packages: streamlit, google-genai, python-dotenv, pydantic.

## Features to build (priority order)

1. Topic input and concept graph generation (LLM returns JSON of concepts and prerequisites)
2. Diagnostic question generation per concept
3. Answer grading with error type (missing prerequisite, misconception, careless mistake)
4. Mastery score per concept and adaptive next-question selection
5. Gap map screen (strong, shaky, root cause)
6. Targeted explanation and re-test loop
7. Demo polish, README screenshots, demo video

## Proposed split

- Prasu: backend and agent logic (items 1-4, 6)
- Abhinav: UI, gap map, README, demo video (items 5, 7), plus question-prompt design

## Rules

- Never commit `.env` or API keys
- Commit small and often, push to `main` or use short-lived branches
- Demo on one subject first (Python/DSA basics), keep the pipeline generic

## Timeline

- Dec 21: repo + skeleton, concept graph working
- Dec 22: questions + grading end to end
- Dec 23: mastery tracking + adaptive loop
- Dec 24: UI polish, bug fixes, test with 5-10 people
- Dec 25 (morning): record demo, submit
