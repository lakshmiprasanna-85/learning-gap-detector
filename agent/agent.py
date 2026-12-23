"""
The agent core: decides what to ask next, tracks mastery, and finds root gaps.

Flow (phase):
    diagnostic -> report -> retest -> done

How the diagnostic is adaptive:
  1. It starts with the MOST ADVANCED concept (the one that depends on the most others).
  2. Right answer  -> everything it depends on is assumed fine, so we skip those questions.
  3. Wrong answer  -> walk BACK through its prerequisites and test them next.
  4. At the end, a weak concept whose prerequisites are all fine is a ROOT GAP.
     A weak concept sitting on top of another weak one is just a downstream symptom.
"""
import uuid

from . import llm
from .mastery import MasteryTracker


class GapDetectorAgent:
    def __init__(self, topic, priority=None):
        """priority: concept ids remembered as weak from earlier sessions (asked first)."""
        self.topic = topic
        self.session_id = uuid.uuid4().hex[:8]

        graph = llm.generate_concept_graph(topic)
        self.concepts = {c["id"]: dict(c) for c in graph["concepts"]}

        # Clean the graph so a messy LLM answer cannot crash us:
        # drop unknown ids and self-references from prerequisites.
        for c in self.concepts.values():
            c["prerequisites"] = [
                p for p in c.get("prerequisites", [])
                if p in self.concepts and p != c["id"]
            ]

        self.order = self._topological_order()      # prerequisites come first
        self.tracker = MasteryTracker(self.concepts)

        self.phase = "diagnostic"
        self.current = None          # the question currently on screen
        self.asked = set()           # question ids already used
        self.skipped = set()         # concepts we could not get a question for
        self.history = []            # every answer given
        self.probe_queue = []        # prerequisites to test next after a wrong answer
        self.priority_queue = [c for c in (priority or []) if c in self.concepts]
        self.retest_queue = []
        self.before = None           # snapshot taken when the report is shown
        self.saved = False

    # ------------------------------------------------------------------
    # Graph helpers
    # ------------------------------------------------------------------
    def _topological_order(self):
        order, seen = [], set()

        def visit(cid):
            if cid in seen:
                return
            seen.add(cid)
            for p in self.concepts[cid]["prerequisites"]:
                visit(p)
            order.append(cid)

        for cid in self.concepts:
            visit(cid)
        return order

    def ancestors(self, cid):
        """Every concept that cid depends on, directly or indirectly."""
        found = set()
        stack = list(self.concepts[cid]["prerequisites"])
        while stack:
            p = stack.pop()
            if p not in found:
                found.add(p)
                stack.extend(self.concepts[p]["prerequisites"])
        found.discard(cid)
        return found

    def _needs_testing(self, cid):
        return self.tracker.status(cid) == "untested" and cid not in self.skipped

    # ------------------------------------------------------------------
    # Choosing the next question
    # ------------------------------------------------------------------
    def _next_concept(self):
        if self.phase == "diagnostic":
            # 1) prerequisites of a concept the student just got wrong
            while self.probe_queue:
                cid = self.probe_queue.pop(0)
                if self._needs_testing(cid):
                    return cid
            # 2) concepts remembered as weak from earlier sessions
            while self.priority_queue:
                cid = self.priority_queue.pop(0)
                if self._needs_testing(cid):
                    return cid
            # 3) otherwise the most advanced concept not yet covered
            todo = [c for c in self.order if self._needs_testing(c)]
            if not todo:
                return None
            todo.sort(key=lambda c: -len(self.ancestors(c)))   # stable: ties keep topo order
            return todo[0]

        if self.phase == "retest":
            while self.retest_queue:
                cid = self.retest_queue.pop(0)
                if self.tracker.status(cid) != "solid":
                    return cid
            return None

        return None

    def _unasked_question(self, cid):
        difficulty = 1 if self.phase == "diagnostic" else 2
        for q in llm.generate_questions(cid, difficulty=difficulty, n=5):
            if q["id"] not in self.asked:
                return q
        return None

    def _end_phase(self):
        if self.phase == "diagnostic":
            self.phase = "report"
            self.before = self.tracker.snapshot()
        elif self.phase == "retest":
            self.phase = "done"

    def get_question(self):
        """
        Return the question to show now, or None if the phase just ended
        (check agent.phase afterwards). Calling it twice returns the same question.
        """
        if self.current is not None:
            return self.current

        while self.phase in ("diagnostic", "retest"):
            cid = self._next_concept()
            if cid is None:
                self._end_phase()
                break
            q = self._unasked_question(cid)
            if q is None:
                self.skipped.add(cid)      # no question available, move on
                continue
            self.current = q
            self.asked.add(q["id"])
            return q
        return None

    # ------------------------------------------------------------------
    # Handling an answer
    # ------------------------------------------------------------------
    def submit_answer(self, choice):
        q = self.current
        result = llm.grade_answer(q, choice)
        correct = bool(result["correct"])
        cid = q["concept_id"]

        self.tracker.update(cid, correct)
        self.history.append({
            "phase": self.phase,
            "concept_id": cid,
            "question_id": q["id"],
            "answer": choice,
            "correct": correct,
            "error_type": result.get("error_type", ""),
            "question": q["question"],
            "correct_answer": q["answer"],
        })

        if self.phase == "diagnostic":
            if correct:
                # Knows the hard thing -> assume the foundations are fine.
                for a in self.ancestors(cid):
                    self.tracker.mark_inferred(a)
            else:
                # Walk back: test this concept's prerequisites next.
                prereqs = [p for p in self.concepts[cid]["prerequisites"] if self._needs_testing(p)]
                prereqs.sort(key=lambda c: -len(self.ancestors(c)))
                self.probe_queue = prereqs + self.probe_queue

        self.current = None
        return {
            "correct": correct,
            "correct_answer": q["answer"],
            "explanation": result.get("explanation", ""),
            "concept": self.concepts[cid]["name"],
        }

    # ------------------------------------------------------------------
    # Report and re-test
    # ------------------------------------------------------------------
    def report(self):
        status = {c: self.tracker.status(c) for c in self.order}
        weak = [c for c in self.order if status[c] == "weak"]

        roots = [
            c for c in weak
            if not any(p in weak for p in self.concepts[c]["prerequisites"])
        ]
        downstream = {
            c: [p for p in self.concepts[c]["prerequisites"] if p in weak]
            for c in weak if c not in roots
        }
        inferred = [c for c in self.order if c in self.tracker.inferred]

        return {
            "status": status,
            "weak": weak,
            "roots": roots,
            "downstream": downstream,
            "inferred": inferred,
        }

    def start_retest(self):
        """Quiz again on every weak concept, foundations first.

        Each weak concept gets up to two questions. A concept that was answered
        wrong in the diagnostic starts at 0.25 mastery, and one correct answer
        only lifts it to 0.625 (still "shaky"). Without the second question a
        single re-test could never actually close a gap.
        """
        if self.phase != "report":
            return
        self.phase = "retest"
        weak = [c for c in self.order if self.tracker.status(c) == "weak"]
        self.retest_queue = weak + weak
        self.current = None
