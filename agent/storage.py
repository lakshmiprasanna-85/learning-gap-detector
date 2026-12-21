"""Saves finished sessions to data/sessions.json so results are not lost."""
import json
import os
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(_ROOT, "data", "sessions.json")


def save_session(agent):
    os.makedirs(os.path.dirname(PATH), exist_ok=True)

    sessions = []
    if os.path.exists(PATH):
        try:
            with open(PATH, "r", encoding="utf-8") as f:
                sessions = json.load(f)
        except (json.JSONDecodeError, OSError):
            sessions = []

    sessions.append({
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "topic": agent.topic,
        "history": agent.history,
        "before": agent.before,
        "after": agent.tracker.snapshot(),
    })

    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(sessions, f, indent=2)
