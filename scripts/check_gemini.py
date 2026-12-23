#!/usr/bin/env python3
"""Check that the Gemini key works and that every LLM function returns usable output.

Run from the project root:

    python scripts/check_gemini.py           # full check, about 4 small API calls
    python scripts/check_gemini.py --quick   # one tiny call, cheapest option

The check uses a temporary cache directory, so it never changes the committed
demo cache in data/cache/. It prints the model that answered each call.
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import llm  # noqa: E402


def masked_key():
    key = llm._api_key()
    if not key:
        return "not set"
    return f"set ({len(key)} characters, starts with {key[:4]}...)"


def model_from_cache(filename):
    try:
        with open(os.path.join(llm.CACHE_DIR, filename), "r", encoding="utf-8") as f:
            return json.load(f).get("model", "?")
    except Exception:
        return "?"


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def fail(message):
    print(f"\nFAIL  {message}")
    print("\nThings to try:")
    print("  1. Open https://aistudio.google.com and create a new API key.")
    print("  2. Put it in .env as:  GEMINI_API_KEY=your_key")
    print("  3. Wait a minute if the free tier says quota exceeded, then rerun.")
    print("  4. Try another model:  GEMINI_MODEL=gemini-2.0-flash python scripts/check_gemini.py")
    return 1


def quick_check():
    print("Sending one tiny prompt to Gemini...")
    text, elapsed = timed(lambda: llm._gemini_text("Reply with exactly: ready"))
    print(f"OK    answered in {elapsed:.1f}s: {text!r}")
    return 0


def full_check():
    topic = "Water cycle"
    print(f"Topic for this check: {topic!r} (not one of the cached demo topics)\n")

    graph, elapsed = timed(lambda: llm.generate_concept_graph(topic))
    model = model_from_cache(f"graph-{llm._slug(topic)}.json")
    ids = [c["id"] for c in graph["concepts"]]
    print(f"OK    generate_concept_graph: {len(ids)} concepts in {elapsed:.1f}s using {model}")
    print(f"      {', '.join(ids)}")
    if len(ids) < llm.MIN_CONCEPTS:
        return fail("the graph has fewer concepts than the app expects")

    concept = graph["concepts"][0]
    questions, elapsed = timed(
        lambda: llm.generate_questions(concept["id"], 1, 2)
    )
    model = model_from_cache(
        f"questions-{concept['id'].replace('.', '-')}-d1.json"
    )
    print(f"OK    generate_questions: {len(questions)} questions in {elapsed:.1f}s using {model}")
    for q in questions:
        print(f"      [{q['id']}] {q['question'][:90]}")
        print(f"      answer: {q['answer']}")

    q = questions[0]
    good = llm.grade_answer(q, q["answer"])
    wrong = next(o for o in q["options"] if o != q["answer"])
    bad = llm.grade_answer(q, wrong)
    print(f"OK    grade_answer: correct choice -> {good['correct']}, wrong choice -> {bad['correct']}")

    explanation, elapsed = timed(
        lambda: llm.explain_concept(
            concept["name"], "missed the basic idea", "Student prefers Telugu and short examples."
        )
    )
    print(f"OK    explain_concept: {elapsed:.1f}s")
    print("      " + explanation.replace("\n", " ")[:240])

    facts, elapsed = timed(
        lambda: llm.extract_facts(
            "I am a CS student and I am preparing for campus placements. I like explanations in Telugu."
        )
    )
    print(f"OK    extract_facts: {elapsed:.1f}s -> {facts}")

    private = llm.extract_facts(
        "My phone number is 9876543210, I have diabetes and I vote for a party."
    )
    leaked = bool(private) and any(
        word in json.dumps(private).lower()
        for word in ("9876543210", "diabetes", "party")
    )
    print(f"OK    privacy filter: {'LEAKED' if leaked else 'no sensitive detail returned'}")
    if leaked:
        return fail("extract_facts returned a sensitive detail")

    print("\nAll checks passed. The Gemini layer is ready for the demo.")
    print("During recording the three demo topics read data/cache/, so they do not use quota.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Check the Gemini key and the LLM layer.")
    parser.add_argument("--quick", action="store_true", help="one tiny call instead of the full check")
    args = parser.parse_args()

    print("Gemini configuration check")
    print(f"  python:  {sys.version.split()[0]}")
    print(f"  key:     {masked_key()}")
    print(f"  models:  {', '.join(llm._models())}")
    print(f"  cached:  {', '.join(llm.cached_topics()) or 'none'}\n")

    if not llm.has_gemini():
        return fail("no Gemini API key found")

    tmp = tempfile.TemporaryDirectory(prefix="lgd-gemini-check-")
    original_cache = llm.CACHE_DIR
    llm.CACHE_DIR = tmp.name
    try:
        return quick_check() if args.quick else full_check()
    except llm.LLMUnavailable as exc:
        return fail(str(exc))
    except Exception as exc:
        return fail(f"{type(exc).__name__}: {exc}")
    finally:
        llm.CACHE_DIR = original_cache
        tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
