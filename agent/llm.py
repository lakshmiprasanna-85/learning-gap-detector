"""
LLM layer.

*** STUB: this file returns FAKE sample data so the rest of the app can run. ***
Abhinav replaces the bodies of the four functions below with real Gemini calls.

Rules for him (so Prasu's code keeps working):
  - keep the function names and arguments exactly as they are
  - keep the return shapes exactly as described in each docstring
  - the "id" of every concept and question must be unique and stable
"""

# ---------------------------------------------------------------------------
# Fake sample data (Python basics). Delete once the real Gemini calls work.
# ---------------------------------------------------------------------------

_SAMPLE_GRAPH = {
    "topic": "Python basics",
    "concepts": [
        {"id": "variables", "name": "Variables", "prerequisites": []},
        {"id": "conditionals", "name": "Conditionals", "prerequisites": ["variables"]},
        {"id": "loops", "name": "Loops", "prerequisites": ["variables", "conditionals"]},
        {"id": "functions", "name": "Functions", "prerequisites": ["variables"]},
        {"id": "lists", "name": "Lists", "prerequisites": ["variables", "loops"]},
        {"id": "recursion", "name": "Recursion", "prerequisites": ["functions", "conditionals"]},
    ],
}


def _q(concept_id, n, question, options, answer, why, difficulty=1):
    return {
        "id": f"{concept_id}-{n}",
        "concept_id": concept_id,
        "question": question,
        "options": options,
        "answer": answer,
        "difficulty": difficulty,
        "explanation": why,
    }


_QUESTION_BANK = {
    "variables": [
        _q("variables", 1, "What is x after:  x = 5  then  x = x + 2 ?",
           ["5", "7", "2", "Error"], "7",
           "x starts at 5, then x + 2 = 7 is stored back into x."),
        _q("variables", 2, "a = 3, then b = a, then a = 10. What is b?",
           ["3", "10", "13", "Error"], "3",
           "b copied the value 3 when it was assigned. Changing a later does not change b.", 2),
    ],
    "conditionals": [
        _q("conditionals", 1, "x = 4. What prints?  if x > 5: print('big')  else: print('small')",
           ["big", "small", "both", "nothing"], "small",
           "4 > 5 is False, so the else branch runs."),
        _q("conditionals", 2, "What does  3 > 2 and 2 > 5  evaluate to?",
           ["True", "False", "3", "Error"], "False",
           "'and' needs both sides True. 2 > 5 is False, so the whole thing is False.", 2),
    ],
    "loops": [
        _q("loops", 1, "What does this print?  for i in range(3): print(i)",
           ["0 1 2", "1 2 3", "0 1 2 3", "Error"], "0 1 2",
           "range(3) gives 0, 1, 2. It starts at 0 and stops before 3."),
        _q("loops", 2, "How many times does  for i in range(5):  run its body?",
           ["4", "5", "6", "0"], "5",
           "range(5) produces 5 values: 0, 1, 2, 3, 4.", 2),
    ],
    "functions": [
        _q("functions", 1, "def f(a): return a * 2    What does f(4) return?",
           ["4", "6", "8", "None"], "8",
           "The function doubles its input, so 4 * 2 = 8."),
        _q("functions", 2, "def g(a, b=3): return a + b    What does g(1) return?",
           ["1", "3", "4", "Error"], "4",
           "b was not given, so it uses its default value 3. 1 + 3 = 4.", 2),
    ],
    "lists": [
        _q("lists", 1, "nums = [10, 20, 30]. What is nums[1]?",
           ["10", "20", "30", "Error"], "20",
           "List positions start at 0, so index 1 is the second item."),
        _q("lists", 2, "nums = [1, 2, 3], then nums.append(4). What is len(nums)?",
           ["3", "4", "5", "Error"], "4",
           "append adds one item to the end, so the list now has 4 items.", 2),
    ],
    "recursion": [
        _q("recursion", 1, "def f(n): return 0 if n == 0 else n + f(n-1)    What is f(3)?",
           ["3", "6", "0", "Infinite loop"], "6",
           "f(3) = 3 + f(2) = 3 + 2 + f(1) = 3 + 2 + 1 + f(0) = 6."),
        _q("recursion", 2, "What is the base case in a recursive function?",
           ["The condition where it stops calling itself", "The very first call to the function",
            "A loop placed inside the function", "The type the function returns"],
           "The condition where it stops calling itself",
           "Without a base case the function would call itself forever.", 2),
    ],
}


# ---------------------------------------------------------------------------
# The four functions Abhinav implements with Gemini
# ---------------------------------------------------------------------------

def generate_concept_graph(topic):
    """
    Return the prerequisite graph for a topic.

    Returns:
        {
          "topic": str,
          "concepts": [
              {"id": "loops", "name": "Loops", "prerequisites": ["variables", "conditionals"]},
              ...
          ]
        }
    Every id in "prerequisites" must be the id of another concept in the same list.
    About 5-8 concepts is plenty.
    """
    graph = {"topic": topic, "concepts": [dict(c) for c in _SAMPLE_GRAPH["concepts"]]}
    return graph


def generate_questions(concept_id, difficulty=1, n=3):
    """
    Return up to n multiple-choice questions for one concept.

    Returns a list of:
        {
          "id": "loops-1",            # unique and stable
          "concept_id": "loops",
          "question": str,
          "options": [str, str, str, str],
          "answer": str,              # must be exactly one of the options
          "difficulty": 1 or 2,
          "explanation": str          # short, why the answer is right
        }
    """
    return list(_QUESTION_BANK.get(concept_id, []))[:n]


def grade_answer(question, student_answer):
    """
    Grade one answer.

    Returns:
        {
          "correct": bool,
          "error_type": "none" | "misconception" | "missing_prerequisite" | "careless",
          "explanation": str
        }
    """
    correct = student_answer == question["answer"]
    return {
        "correct": correct,
        "error_type": "none" if correct else "misconception",
        "explanation": question.get("explanation", ""),
    }


def explain_concept(concept_name, weak_reason=""):
    """
    Return a short, friendly explanation (a few sentences) that helps a student
    fix a gap in this concept. weak_reason says why it is being explained,
    for example "root gap" or "weak because of: Functions".
    """
    return (
        f"Review the basics of {concept_name}, then try a few small practice problems. "
        "(Placeholder text. The real explanation will come from Gemini.)"
    )
