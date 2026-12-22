"""
Long-term memory store (PS08).

One JSON file per student: data/memory/<student>.json

A memory item is one small fact about the student:
    weak_concept   "Loops" is a weak spot (value: "root gap" / "weak: depends on X" / "improving")
    misconception  a specific wrong belief seen in an answer
    goal           e.g. "crack Amazon placements"
    preference     e.g. language = Telugu, format = short examples
    history        one-line summary of a past session

Rules the store enforces:
  - One item per (type, key). Saving the same key again UPDATES it, never duplicates.
  - Same value again  -> "confirmed" (evidence goes up).  New value -> "updated" (old value kept in versions).
  - A fact the student STATED about goals/preferences is not overwritten by something we only INFERRED.
  - Items belong to one agent. Another agent only sees an item if it is listed in shared_with.
  - The student can edit, delete, export and import everything.
"""
import json
import os
import re
import tempfile
import time
import uuid

SCHEMA_VERSION = 1

TYPES = ("weak_concept", "misconception", "goal", "preference", "history")
PROFILE_TYPES = ("goal", "preference")          # things the student tells us about themselves
STATUSES = ("active", "resolved", "stale")
SOURCES = ("stated", "inferred")

DAY = 86400.0
STALE_DAYS = 30        # not confirmed for this long -> "stale"
FORGET_DAYS = 180      # stale for this long -> dropped by forget_old()
HISTORY_CAP = 20       # keep only the newest history items
VERSIONS_CAP = 10

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEMORY_DIR = os.path.join(_ROOT, "data", "memory")

DEFAULT_AGENT = "gap_detector"


def slugify(name):
    s = re.sub(r"[^a-z0-9]+", "-", str(name).strip().lower()).strip("-")
    return s or "student"


def _norm(value):
    return re.sub(r"\s+", " ", str(value).strip().lower())


class MemoryStore:
    def __init__(self, student, directory=MEMORY_DIR, persist=True):
        self.student = str(student).strip() or "student"
        self.persist = persist
        self.path = os.path.join(directory, slugify(self.student) + ".json") if persist else None
        self.items = {}          # id -> item dict
        if persist:
            self._load()

    # ------------------------------------------------------------------
    # Saving and loading
    # ------------------------------------------------------------------
    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            items = self._validated_items(data)
        except (OSError, ValueError):
            # Corrupt file: keep a copy, start fresh instead of crashing the app.
            try:
                os.replace(self.path, self.path + ".bad")
            except OSError:
                pass
            return
        self.items = {i["id"]: i for i in items}

    def save(self):
        if not self.persist:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        payload = json.dumps(self._payload(), indent=2, ensure_ascii=False)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp, self.path)            # atomic: never a half-written file
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def _payload(self):
        return {
            "schema_version": SCHEMA_VERSION,
            "student": self.student,
            "items": sorted(self.items.values(), key=lambda i: i["created_at"]),
        }

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------
    def get(self, item_id):
        return self.items.get(item_id)

    def find(self, type_, key):
        for it in self.items.values():
            if it["type"] == type_ and it["key"] == key:
                return it
        return None

    def list(self, type_=None, status=None):
        out = [
            i for i in self.items.values()
            if (type_ is None or i["type"] == type_) and (status is None or i["status"] == status)
        ]
        return sorted(out, key=lambda i: (i["created_at"], i["id"]))

    def visible_to(self, agent):
        """Only what this agent is allowed to see: its own items + items shared with it."""
        return [
            i for i in self.list()
            if i["owner_agent"] == agent or agent in i["shared_with"]
        ]

    def __len__(self):
        return len(self.items)

    # ------------------------------------------------------------------
    # Writing: add or update (never duplicate)
    # ------------------------------------------------------------------
    def upsert(self, type_, key, value, *, label="", topic="", concept_id="", tags=None,
               source="inferred", confidence=0.6, owner_agent=DEFAULT_AGENT,
               session=None, now=None):
        """
        Save one fact. Returns (item, action) where action is one of:
          "created"    brand new
          "confirmed"  same fact seen again
          "updated"    value changed (old value is kept in item["versions"])
          "unchanged"  same fact from the same session, nothing to do
          "ignored"    an inferred value tried to overwrite something the student stated
        """
        if type_ not in TYPES:
            raise ValueError(f"unknown memory type: {type_}")
        if source not in SOURCES:
            raise ValueError(f"unknown source: {source}")
        value = str(value).strip()
        key = str(key).strip()
        if not value or not key:
            raise ValueError("key and value must not be empty")
        now = time.time() if now is None else now

        it = self.find(type_, key)
        if it is None:
            it = {
                "id": uuid.uuid4().hex[:8],
                "type": type_, "key": key, "value": value,
                "label": label or key, "topic": topic, "concept_id": concept_id,
                "tags": list(tags or []),
                "status": "active", "source": source,
                "confidence": round(float(confidence), 2), "evidence_count": 1,
                "owner_agent": owner_agent, "shared_with": [],
                "created_at": now, "updated_at": now, "last_confirmed_at": now,
                "last_session": session, "versions": [],
            }
            self.items[it["id"]] = it
            self.save()
            return it, "created"

        same_value = _norm(it["value"]) == _norm(value)

        # The student's own words about themselves beat our guesses.
        if (type_ in PROFILE_TYPES and it["source"] == "stated"
                and source == "inferred" and not same_value):
            return it, "ignored"

        if same_value and it["status"] == "active" and session is not None \
                and it.get("last_session") == session:
            return it, "unchanged"

        was_active = it["status"] == "active"
        if same_value:
            it["evidence_count"] += 1
            it["confidence"] = round(min(1.0, it["confidence"] + 0.1), 2)
            action = "confirmed" if (was_active or it["status"] == "stale") else "updated"
        else:
            it["versions"].append({"value": it["value"], "source": it["source"], "at": it["updated_at"]})
            it["versions"] = it["versions"][-VERSIONS_CAP:]
            it["value"] = value
            it["evidence_count"] += 1
            it["confidence"] = round(float(confidence), 2)
            action = "updated"

        if source == "stated":
            it["source"] = "stated"
        it["status"] = "active"
        it["updated_at"] = now
        it["last_confirmed_at"] = now
        it["last_session"] = session
        if label:
            it["label"] = label
        if topic:
            it["topic"] = topic
        if concept_id:
            it["concept_id"] = concept_id
        if tags:
            it["tags"] = list(tags)
        self.save()
        return it, action

    # ------------------------------------------------------------------
    # Student controls: edit, delete, share
    # ------------------------------------------------------------------
    def edit(self, item_id, value, now=None):
        """The student corrects an item. Their word counts as stated and fully trusted."""
        it = self._must_get(item_id)
        value = str(value).strip()
        if not value:
            raise ValueError("value must not be empty")
        now = time.time() if now is None else now
        if _norm(value) != _norm(it["value"]):
            it["versions"].append({"value": it["value"], "source": it["source"], "at": it["updated_at"]})
            it["versions"] = it["versions"][-VERSIONS_CAP:]
            it["value"] = value
        it["source"] = "stated"
        it["confidence"] = 1.0
        it["status"] = "active"
        it["updated_at"] = now
        it["last_confirmed_at"] = now
        self.save()
        return it

    def delete(self, item_id):
        """Hard delete: the item is gone from memory and from the file. Returns True if it existed."""
        existed = self.items.pop(item_id, None) is not None
        if existed:
            self.save()
        return existed

    def clear(self):
        self.items.clear()
        self.save()

    def set_sharing(self, item_id, agents):
        it = self._must_get(item_id)
        it["shared_with"] = sorted({str(a) for a in agents if a and a != it["owner_agent"]})
        self.save()
        return it

    def set_status(self, item_id, status, now=None):
        if status not in STATUSES:
            raise ValueError(f"unknown status: {status}")
        it = self._must_get(item_id)
        now = time.time() if now is None else now
        if it["status"] != status:
            it["status"] = status
            it["updated_at"] = now
            self.save()
        return it

    def _must_get(self, item_id):
        it = self.items.get(item_id)
        if it is None:
            raise KeyError(f"no memory item with id {item_id}")
        return it

    # ------------------------------------------------------------------
    # Keeping memory fresh
    # ------------------------------------------------------------------
    def refresh_staleness(self, now=None):
        """Active performance items not confirmed for STALE_DAYS become 'stale'. Returns how many."""
        now = time.time() if now is None else now
        n = 0
        for it in self.items.values():
            if it["status"] == "active" and it["type"] in ("weak_concept", "misconception"):
                if now - it["last_confirmed_at"] > STALE_DAYS * DAY:
                    it["status"] = "stale"
                    n += 1
        if n:
            self.save()
        return n

    def forget_old(self, now=None):
        """Drop items that went stale long ago and old history beyond the cap. Returns how many."""
        now = time.time() if now is None else now
        drop = [
            i["id"] for i in self.items.values()
            if i["status"] == "stale" and now - i["last_confirmed_at"] > FORGET_DAYS * DAY
        ]
        history = [i for i in self.list("history") if i["id"] not in drop]
        history.sort(key=lambda i: i["updated_at"])
        if len(history) > HISTORY_CAP:
            drop += [i["id"] for i in history[:len(history) - HISTORY_CAP]]
        for item_id in drop:
            self.items.pop(item_id, None)
        if drop:
            self.save()
        return len(drop)

    # ------------------------------------------------------------------
    # Portable memory: export / import
    # ------------------------------------------------------------------
    def export_json(self):
        return json.dumps(self._payload(), indent=2, ensure_ascii=False)

    def import_json(self, text, mode="merge"):
        """
        Load an exported file. mode="merge" keeps the newer version of each fact,
        mode="replace" swaps everything. Raises ValueError (and changes NOTHING) on bad input.
        Returns the number of items added or updated.
        """
        if mode not in ("merge", "replace"):
            raise ValueError("mode must be 'merge' or 'replace'")
        try:
            data = json.loads(text)
        except (TypeError, ValueError) as e:
            raise ValueError(f"not valid JSON: {e}")
        incoming = self._validated_items(data)      # raises before we touch anything

        if mode == "replace":
            self.items = {i["id"]: i for i in incoming}
            self.save()
            return len(incoming)

        changed = 0
        for new in incoming:
            cur = self.find(new["type"], new["key"])
            if cur is None:
                if new["id"] in self.items:         # id clash with a different fact
                    new["id"] = uuid.uuid4().hex[:8]
                self.items[new["id"]] = new
                changed += 1
            elif new["updated_at"] > cur["updated_at"]:
                new["id"] = cur["id"]
                self.items[cur["id"]] = new
                changed += 1
        if changed:
            self.save()
        return changed

    @staticmethod
    def _validated_items(data):
        if not isinstance(data, dict):
            raise ValueError("memory file must be a JSON object")
        version = data.get("schema_version")
        if not isinstance(version, int) or version < 1 or version > SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {version!r}")
        raw = data.get("items")
        if not isinstance(raw, list):
            raise ValueError("'items' must be a list")

        out, seen = [], set()
        for n, r in enumerate(raw, 1):
            if not isinstance(r, dict):
                raise ValueError(f"item {n} is not an object")
            if r.get("type") not in TYPES:
                raise ValueError(f"item {n}: bad type {r.get('type')!r}")
            for f in ("key", "value"):
                if not isinstance(r.get(f), str) or not r[f].strip():
                    raise ValueError(f"item {n}: '{f}' must be a non-empty string")
            status = r.get("status", "active")
            if status not in STATUSES:
                raise ValueError(f"item {n}: bad status {status!r}")
            source = r.get("source", "inferred")
            if source not in SOURCES:
                raise ValueError(f"item {n}: bad source {source!r}")
            ident = r.get("id") if isinstance(r.get("id"), str) and r.get("id") else uuid.uuid4().hex[:8]
            if (r["type"], r["key"]) in seen:
                raise ValueError(f"item {n}: duplicate {r['type']}/{r['key']}")
            seen.add((r["type"], r["key"]))

            def num(name, default):
                v = r.get(name, default)
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(f"item {n}: '{name}' must be a number")
                return v

            now = time.time()
            shared = r.get("shared_with", [])
            tags = r.get("tags", [])
            versions = r.get("versions", [])
            if not isinstance(shared, list) or not isinstance(tags, list) or not isinstance(versions, list):
                raise ValueError(f"item {n}: shared_with/tags/versions must be lists")
            out.append({
                "id": ident, "type": r["type"], "key": r["key"].strip(), "value": r["value"].strip(),
                "label": str(r.get("label") or r["key"]), "topic": str(r.get("topic", "")),
                "concept_id": str(r.get("concept_id", "")), "tags": [str(t) for t in tags],
                "status": status, "source": source,
                "confidence": min(1.0, max(0.0, float(num("confidence", 0.6)))),
                "evidence_count": int(num("evidence_count", 1)),
                "owner_agent": str(r.get("owner_agent") or DEFAULT_AGENT),
                "shared_with": [str(a) for a in shared],
                "created_at": float(num("created_at", now)), "updated_at": float(num("updated_at", now)),
                "last_confirmed_at": float(num("last_confirmed_at", num("updated_at", now))),
                "last_session": r.get("last_session"),
                "versions": [v for v in versions if isinstance(v, dict)],
            })
        return out
