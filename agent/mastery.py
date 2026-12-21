"""Mastery tracking: one score per concept, from 0.0 (no idea) to 1.0 (solid)."""


class MasteryTracker:
    START = 0.5        # score before we know anything
    LEARN_RATE = 0.5   # how far one answer moves the score
    INFERRED = 0.75    # score given to concepts we assume are fine

    # status cut-offs
    WEAK_BELOW = 0.5
    SOLID_FROM = 0.75

    def __init__(self, concept_ids):
        self.score = {c: self.START for c in concept_ids}
        self.attempts = {c: 0 for c in concept_ids}
        self.inferred = set()

    def update(self, concept_id, correct):
        """Move the score towards 1.0 for a right answer, towards 0.0 for a wrong one."""
        target = 1.0 if correct else 0.0
        self.score[concept_id] += self.LEARN_RATE * (target - self.score[concept_id])
        self.attempts[concept_id] += 1
        self.inferred.discard(concept_id)

    def mark_inferred(self, concept_id):
        """
        Student answered a harder concept correctly, so we assume its prerequisite
        is fine without asking. Never overrides a concept that was actually tested.
        """
        if self.attempts[concept_id] == 0 and concept_id not in self.inferred:
            self.inferred.add(concept_id)
            self.score[concept_id] = self.INFERRED

    def status(self, concept_id):
        """Return one of: untested, weak, shaky, solid."""
        if self.attempts[concept_id] == 0 and concept_id not in self.inferred:
            return "untested"
        s = self.score[concept_id]
        if s < self.WEAK_BELOW:
            return "weak"
        if s < self.SOLID_FROM:
            return "shaky"
        return "solid"

    def snapshot(self):
        """Copy of all scores and statuses right now (used for before/after)."""
        return {
            c: {"score": round(self.score[c], 3), "status": self.status(c)}
            for c in self.score
        }
