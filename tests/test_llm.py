"""Offline tests for the Gemini layer.

Run from the project root:   python -m unittest tests.test_llm -v

No network and no API key are needed: the model is replaced with a fake, and
the tests use a temporary cache directory. They check the promises the rest of
the app relies on: stable ids, valid shapes, cache reuse, graceful failure.
"""
import json
import os
import tempfile
import unittest
from unittest import mock

from agent import llm

GRAPH = {
    "topic": "SQL joins",
    "concepts": [
        {"id": "tables", "name": "Tables", "prerequisites": []},
        {"id": "keys", "name": "Keys", "prerequisites": ["tables"]},
        {"id": "inner-join", "name": "INNER JOIN", "prerequisites": ["keys"]},
    ],
}

QUESTIONS = [
    {"id": "1", "question": "Which rows does an inner join keep?",
     "options": ["Only matches", "All left rows", "All right rows", "All rows"],
     "answer": "Only matches", "explanation": "It keeps matching pairs."},
    {"id": "2", "question": "Broken: answer is not an option",
     "options": ["a", "b", "c", "d"], "answer": "z", "explanation": ""},
    {"id": "3", "question": "Broken: duplicate options",
     "options": ["a", "a", "b", "c"], "answer": "a", "explanation": ""},
]


class GeminiLayerTests(unittest.TestCase):
    def setUp(self):
        self._cache_dir = llm.CACHE_DIR
        self._tmp = tempfile.TemporaryDirectory()
        llm.CACHE_DIR = self._tmp.name
        self._env = {}
        for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            self._env[name] = os.environ.pop(name, None)

    def tearDown(self):
        llm.CACHE_DIR = self._cache_dir
        for name, value in self._env.items():
            if value is not None:
                os.environ[name] = value
        self._tmp.cleanup()

    # -- graph -------------------------------------------------------------
    def test_graph_ids_are_prefixed_and_prerequisites_valid(self):
        with mock.patch.object(llm, "has_gemini", return_value=True), \
                mock.patch.object(llm, "_gemini_json", return_value=(GRAPH, "fake")):
            graph = llm.generate_concept_graph("SQL joins")

        ids = [c["id"] for c in graph["concepts"]]
        self.assertEqual(ids, ["sql-joins.tables", "sql-joins.keys", "sql-joins.inner-join"])
        self.assertEqual(graph["concepts"][2]["prerequisites"], ["sql-joins.keys"])
        for concept in graph["concepts"]:
            for prereq in concept["prerequisites"]:
                self.assertIn(prereq, ids)

    def test_graph_is_cached_and_reused_without_the_model(self):
        with mock.patch.object(llm, "has_gemini", return_value=True), \
                mock.patch.object(llm, "_gemini_json", return_value=(GRAPH, "fake")) as first:
            once = llm.generate_concept_graph("SQL joins")
        with mock.patch.object(llm, "has_gemini", return_value=False), \
                mock.patch.object(llm, "_gemini_json", side_effect=AssertionError("network used")):
            twice = llm.generate_concept_graph("SQL joins")
        self.assertEqual(once, twice)
        self.assertEqual(first.call_count, 1)

    def test_unusable_graph_raises_a_clear_error(self):
        with mock.patch.object(llm, "has_gemini", return_value=True), \
                mock.patch.object(llm, "_gemini_json", return_value=({"concepts": []}, "fake")):
            with self.assertRaises(llm.LLMUnavailable):
                llm.generate_concept_graph("Underwater basket weaving")

    def test_parse_json_accepts_code_fences_and_chatter(self):
        self.assertEqual(llm._parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(llm._parse_json('Here you go: [1, 2] done'), [1, 2])
        with self.assertRaises(llm.LLMUnavailable):
            llm._parse_json("this is not json")

    # -- questions ---------------------------------------------------------
    def test_questions_are_valid_and_difficulty_is_in_the_id(self):
        with mock.patch.object(llm, "has_gemini", return_value=True), \
                mock.patch.object(llm, "_gemini_json", return_value=(QUESTIONS, "fake")):
            hard = llm.generate_questions("sql-joins.keys", 1, 3)
        self.assertEqual(len(hard), 1)                       # the two broken items were dropped
        self.assertTrue(hard[0]["id"].startswith("sql-joins.keys-1-"))
        self.assertEqual(len(hard[0]["options"]), 4)
        self.assertIn(hard[0]["answer"], hard[0]["options"])

        with mock.patch.object(llm, "has_gemini", return_value=True), \
                mock.patch.object(llm, "_gemini_json", return_value=(QUESTIONS, "fake")):
            retest = llm.generate_questions("sql-joins.keys", 2, 3)
        self.assertTrue(retest[0]["id"].startswith("sql-joins.keys-2-"))
        self.assertNotEqual(hard[0]["id"], retest[0]["id"])

    def test_questions_come_back_identical_from_cache(self):
        with mock.patch.object(llm, "has_gemini", return_value=True), \
                mock.patch.object(llm, "_gemini_json", return_value=(QUESTIONS, "fake")):
            once = llm.generate_questions("sql-joins.keys", 1, 5)
        with mock.patch.object(llm, "has_gemini", return_value=False), \
                mock.patch.object(llm, "_gemini_json", side_effect=AssertionError("network used")):
            twice = llm.generate_questions("sql-joins.keys", 1, 5)
        self.assertEqual(once, twice)

    def test_unknown_concept_without_a_key_returns_empty_list(self):
        with mock.patch.object(llm, "has_gemini", return_value=False):
            self.assertEqual(llm.generate_questions("unknown.concept", 1, 3), [])

    # -- grading -----------------------------------------------------------
    def test_grade_answer_is_plain_equality(self):
        question = {"answer": "20", "explanation": "index 1"}
        self.assertTrue(llm.grade_answer(question, "20")["correct"])
        self.assertFalse(llm.grade_answer(question, " 20")["correct"])
        self.assertFalse(llm.grade_answer(question, "20 ")["correct"])
        self.assertFalse(llm.grade_answer(question, None)["correct"])
        self.assertEqual(llm.grade_answer(question, "20")["error_type"], "none")
        self.assertEqual(llm.grade_answer(question, "10")["error_type"], "misconception")

    # -- explanations ------------------------------------------------------
    def test_explanation_cache_key_includes_memory_context(self):
        prompts = []

        def fake_text(prompt):
            prompts.append(prompt)
            label = "personalised" if "Telugu" in prompt else "plain"
            return (f"A {label} worked example that fixes the gap. " * 3, "fake")

        with mock.patch.object(llm, "has_gemini", return_value=True), \
                mock.patch.object(llm, "_gemini_text", side_effect=fake_text):
            plain = llm.explain_concept("Loops", "root gap")
            personal = llm.explain_concept("Loops", "root gap", "Student memory: language: Telugu")

        self.assertNotEqual(plain, personal)
        self.assertEqual(len(prompts), 2)
        self.assertIn("Telugu", prompts[1])
        self.assertTrue(os.path.exists(os.path.join(llm.CACHE_DIR, llm._explain_filename("Loops", "root gap", ""))))
        self.assertTrue(os.path.exists(os.path.join(llm.CACHE_DIR, llm._explain_filename("Loops", "root gap", "Student memory: language: Telugu"))))

        # The context-specific answer is cached too.
        with mock.patch.object(llm, "has_gemini", return_value=False), \
                mock.patch.object(llm, "_gemini_text", side_effect=AssertionError("network used")):
            self.assertEqual(personal, llm.explain_concept("Loops", "root gap", "Student memory: language: Telugu"))

    def test_explain_concept_still_accepts_two_arguments(self):
        with mock.patch.object(llm, "has_gemini", return_value=False):
            text = llm.explain_concept("Functions")
        self.assertIn("Functions", text)

    # -- fact extraction ---------------------------------------------------
    def test_extract_facts_filters_and_normalises(self):
        raw = [
            {"type": "goal", "key": "goal", "value": "crack Amazon placements"},
            {"type": "preference", "key": "preferred_language", "value": "Telugu"},
            {"type": "preference", "key": "religion", "value": "Hindu"},
            {"type": "preference", "key": "language", "value": "call me on 9876543210"},
            {"type": "evil", "key": "x", "value": "y"},
            {"type": "goal", "key": "career_goal", "value": "clear GATE"},
        ]
        with mock.patch.object(llm, "has_gemini", return_value=True), \
                mock.patch.object(llm, "_gemini_json", return_value=(raw, "fake")):
            facts = llm.extract_facts("I want to crack Amazon placements and prepar for GATE in Telugu")

        self.assertEqual(facts, [
            {"type": "goal", "key": "goal", "value": "crack Amazon placements"},
            {"type": "preference", "key": "language", "value": "Telugu"},
            {"type": "goal", "key": "goal", "value": "clear GATE"},
        ])

    def test_extract_facts_empty_and_unavailable(self):
        self.assertEqual(llm.extract_facts("   "), [])
        with mock.patch.object(llm, "has_gemini", return_value=False):
            self.assertIsNone(llm.extract_facts("Please explain in Telugu"))

    # -- committed demo cache ---------------------------------------------
    def test_demo_cache_is_committed_and_loads_offline(self):
        llm.CACHE_DIR = self._cache_dir
        try:
            with mock.patch.object(llm, "has_gemini", return_value=False):
                for topic in llm.DEMO_TOPICS:
                    graph = llm.generate_concept_graph(topic)
                    self.assertGreaterEqual(len(graph["concepts"]), 5, topic)
                    for concept in graph["concepts"]:
                        questions = llm.generate_questions(concept["id"], 1, 5)
                        self.assertTrue(questions, (topic, concept["id"]))
                        self.assertTrue(llm.explain_concept(concept["name"], "root gap").strip())
        finally:
            llm.CACHE_DIR = self._tmp.name


if __name__ == "__main__":
    unittest.main(verbosity=2)
