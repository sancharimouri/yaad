"""Yaad's memory: one SQLite file per patient. Pure stdlib, no model code here.

What is kept (owner decisions 2026-12-21): text extracts of conversations (never recordings), object sightings
with a confidence that fades with time, questions (to spot repeats), reminders (AI-proposed ones need approval),
a few images worth reviewing, and an event log the weekly/monthly reports are built from.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from array import array

SCHEMA = """
CREATE TABLE IF NOT EXISTS people(id INTEGER PRIMARY KEY, name TEXT UNIQUE, relation TEXT, note TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS embeddings(person_id INTEGER, kind TEXT CHECK(kind IN ('face','voice')), vec BLOB);
CREATE TABLE IF NOT EXISTS objects(name TEXT PRIMARY KEY, status TEXT CHECK(status IN ('listed','candidate','proposed','rejected')),
    half_life_h REAL DEFAULT 4, seen_days TEXT DEFAULT '[]', asked INTEGER DEFAULT 0, words TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS sightings(id INTEGER PRIMARY KEY, ts REAL, object TEXT, location TEXT, room TEXT,
    source TEXT CHECK(source IN ('voice','camera','cctv')), confidence REAL, speaker TEXT, image TEXT);
CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY, ts REAL, speaker TEXT, type TEXT, summary TEXT,
    object TEXT, location TEXT, due TEXT, remind INTEGER);
CREATE TABLE IF NOT EXISTS reminders(id INTEGER PRIMARY KEY, created REAL, text TEXT, schedule TEXT,
    status TEXT CHECK(status IN ('active','proposed','rejected','done')), source TEXT, approved_by TEXT);
CREATE TABLE IF NOT EXISTS questions(id INTEGER PRIMARY KEY, ts REAL, text TEXT, vec BLOB, answer TEXT, repeat_of INTEGER, obj TEXT);
CREATE TABLE IF NOT EXISTS images(id INTEGER PRIMARY KEY, ts REAL, path TEXT, reason TEXT, people TEXT);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, ts REAL, kind TEXT, data TEXT);
CREATE INDEX IF NOT EXISTS s_obj ON sightings(object, ts);
CREATE INDEX IF NOT EXISTS e_kind ON events(kind, ts);
"""

# starting confidence by source; fades with the object's half-life (spectacles move more than a cupboard)
P0 = {"voice": 0.9, "cctv": 1.0}
NEW_OBJECT_DAYS, NEW_OBJECT_ASKS = 3, 2      # seen on 3 different days, or asked about twice -> propose to caregiver
REPEAT_SIM, REPEAT_WINDOW_H = 0.9, 24   # e5-small scores unrelated short questions ~0.88


def vec(v) -> bytes:
    return array("f", v).tobytes()


def unvec(b) -> list[float]:
    a = array("f")
    a.frombytes(b)
    return list(a)


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb + 1e-9)


class Memory:
    def __init__(self, path=":memory:", clock=time.time):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        for ddl in ("ALTER TABLE questions ADD COLUMN obj TEXT",           # databases made before these columns
                    "ALTER TABLE objects ADD COLUMN words TEXT DEFAULT ''"):
            try:
                self.db.execute(ddl)
            except sqlite3.OperationalError:
                pass
        self.now = clock

    def q(self, sql, *args):
        return self.db.execute(sql, args).fetchall()

    def x(self, sql, *args):
        cur = self.db.execute(sql, args)
        self.db.commit()
        return cur.lastrowid

    def log(self, kind, **data):
        return self.x("INSERT INTO events(ts,kind,data) VALUES(?,?,?)", self.now(), kind, json.dumps(data, ensure_ascii=False))

    # ---- people (faces + voices, pre-enrolled by the family)
    def add_person(self, name, relation, note=""):
        self.x("INSERT OR IGNORE INTO people(name,relation,note) VALUES(?,?,?)", name, relation, note)
        return self.q("SELECT id FROM people WHERE name=?", name)[0]["id"]

    def add_embedding(self, person_id, kind, v):
        self.x("INSERT INTO embeddings VALUES(?,?,?)", person_id, kind, vec(v))

    def identify(self, kind, v, threshold):
        """Best enrolled person for a face/voice embedding, or None below threshold. Returns (row, score)."""
        best, score = None, -1.0
        for r in self.q("SELECT p.*, e.vec FROM embeddings e JOIN people p ON p.id=e.person_id WHERE e.kind=?", kind):
            s = cosine(v, unvec(r["vec"]))
            if s > score:
                best, score = r, s
        return (best, score) if score >= threshold else (None, score)

    # ---- objects
    def list_object(self, name, half_life_h=4.0, status="listed"):
        self.x("INSERT INTO objects(name,status,half_life_h) VALUES(?,?,?) ON CONFLICT(name) DO UPDATE SET "
               "status=excluded.status, half_life_h=excluded.half_life_h", name, status, half_life_h)

    def set_words(self, name, words):
        """The family's own words for an object ("চশমা, ঐনক"), comma-separated: lets 'where is X' skip the LLM."""
        self.x("UPDATE objects SET words=? WHERE name=?", ",".join(w.strip() for w in words.split(",") if w.strip()),
               name.lower().strip())

    def backup(self, folder, keep=7):
        """Nightly copy (SQLite online backup: safe while the hub runs); the newest `keep` copies stay."""
        os.makedirs(folder, exist_ok=True)
        dest = sqlite3.connect(os.path.join(folder, time.strftime("memory-%Y-%m-%d.db", time.localtime(self.now()))))
        self.db.backup(dest)
        dest.close()
        for old in sorted(f for f in os.listdir(folder) if f.startswith("memory-"))[:-keep]:
            os.remove(os.path.join(folder, old))

    def object_words(self):
        return {r["name"]: tuple(w for w in r["words"].split(",") if w)
                for r in self.q("SELECT name, words FROM objects WHERE status IN ('listed','candidate') AND words!=''")}

    def objects(self, status="listed"):
        return [r["name"] for r in self.q("SELECT name FROM objects WHERE status=?", status)]

    def saw(self, obj, location, source, confidence=None, room=None, speaker=None, image=None):
        """Record where an object was. Camera confidence = detector score (capped); voice/CCTV fixed."""
        name = obj.lower().strip()
        known = self.q("SELECT status FROM objects WHERE name=?", name)
        if not known:      # unlisted object (prompt-free detector or someone mentioned it): track as candidate
            self.list_object(name, status="candidate")
        p = P0.get(source) or min(0.85, 0.5 + 0.5 * (confidence or 0.5))
        self._seen_today(name)
        return self.x("INSERT INTO sightings(ts,object,location,room,source,confidence,speaker,image) VALUES(?,?,?,?,?,?,?,?)",
                      self.now(), name, location, room, source, p, speaker, image)

    def _seen_today(self, name):
        day = time.strftime("%Y-%m-%d", time.localtime(self.now()))
        days = set(json.loads(self.q("SELECT seen_days FROM objects WHERE name=?", name)[0]["seen_days"]))
        if day not in days:
            days.add(day)
            self.x("UPDATE objects SET seen_days=? WHERE name=?", json.dumps(sorted(days)[-30:]), name)
        self._maybe_propose(name)

    def asked_about(self, obj):
        name = obj.lower().strip()
        if not self.q("SELECT 1 FROM objects WHERE name=?", name):
            self.list_object(name, status="candidate")
        self.x("UPDATE objects SET asked=asked+1 WHERE name=?", name)
        self._maybe_propose(name)

    def _maybe_propose(self, name):
        r = self.q("SELECT * FROM objects WHERE name=?", name)[0]
        if r["status"] == "candidate" and (len(json.loads(r["seen_days"])) >= NEW_OBJECT_DAYS or r["asked"] >= NEW_OBJECT_ASKS):
            self.x("UPDATE objects SET status='proposed' WHERE name=?", name)
            self.log("object_proposed", object=name, days=len(json.loads(r["seen_days"])), asked=r["asked"])

    def where(self, obj, top=2):
        """Last known places for an object, newest first, with confidence faded by time.
        Only a live CCTV look gives certainty; anything older is a probability (owner decision)."""
        name = obj.lower().strip()
        hl = self.q("SELECT half_life_h FROM objects WHERE name=?", name)
        hl = hl[0]["half_life_h"] if hl else 4.0
        out, places = [], set()
        for r in self.q("SELECT * FROM sightings WHERE object=? ORDER BY ts DESC LIMIT 50", name):
            key = (r["location"] or "", r["room"] or "")
            if key in places:
                continue
            places.add(key)
            age_h = (self.now() - r["ts"]) / 3600
            out.append({**dict(r), "age_h": round(age_h, 2), "confidence": round(r["confidence"] * 0.5 ** (age_h / hl), 3)})
            if len(out) == top:
                break
        if len(out) > 1 and out[1]["ts"] < out[0]["ts"]:   # an older place can't beat a newer sighting
            out[1]["confidence"] = min(out[1]["confidence"], round(out[0]["confidence"] * 0.5, 3))
        return out

    # ---- conversation notes (text only; the recording is never stored)
    def note(self, speaker, item):
        nid = self.x("INSERT INTO notes(ts,speaker,type,summary,object,location,due,remind) VALUES(?,?,?,?,?,?,?,?)",
                     self.now(), speaker, item["type"], item["summary"], item.get("object"), item.get("location"),
                     item.get("when"), int(bool(item.get("remind_patient"))))
        # Small LLMs file "I put the keys on the cupboard" as a reminder_request: an object with a place and no time
        # is a placement, whatever the label says.
        loc = (item.get("location") or "").strip()
        placed = bool(item.get("object")) and loc.lower() not in ("", "unknown", "none", "null") and \
            (item["type"] == "object_location" or not item.get("when"))
        if placed:
            self.saw(item["object"], loc, "voice", speaker=speaker)
        if item["type"] == "reminder_request" and not placed:
            self.propose_reminder(item["summary"], item.get("when") or "", source=f"heard from {speaker}")
        return nid

    def recent_notes(self, hours=48):
        return self.q("SELECT * FROM notes WHERE ts>=? ORDER BY ts", self.now() - hours * 3600)

    # ---- reminders: caregiver ones are active at once; AI ones wait for a human (owner decision)
    def add_reminder(self, text, schedule, approved_by):
        return self.x("INSERT INTO reminders(created,text,schedule,status,source,approved_by) VALUES(?,?,?,?,?,?)",
                      self.now(), text, schedule, "active", "caregiver", approved_by)

    def propose_reminder(self, text, schedule, source="ai"):
        if self.q("SELECT 1 FROM reminders WHERE text=? AND status IN ('proposed','active')", text):
            return None
        rid = self.x("INSERT INTO reminders(created,text,schedule,status,source) VALUES(?,?,?,?,?)",
                     self.now(), text, schedule, "proposed", source)
        self.log("reminder_proposed", id=rid, text=text)
        return rid

    def mine_routines(self, days=7, min_days=4):
        """Self-built routines: the same object asked about in the same hour on >= min_days of the last days.
        Proposed only; a person must approve (owner decision)."""
        since = self.now() - days * 86400
        seen = {}
        for r in self.q("SELECT ts, data FROM events WHERE kind='object_question' AND ts>=?", since):
            obj = json.loads(r["data"]).get("object")
            lt = time.localtime(r["ts"])
            seen.setdefault((obj, lt.tm_hour), set()).add(time.strftime("%Y-%m-%d", lt))
        out = []
        for (obj, hour), ds in seen.items():
            if obj and len(ds) >= min_days:
                rid = self.propose_reminder(f"Around {hour:02d}:00 the patient often asks about the {obj}. "
                                            f"Remind them where it is, or what it is for, at {hour:02d}:00?",
                                            f"daily {hour:02d}:00", source="pattern")
                if rid:
                    out.append(rid)
        return out

    def review_reminder(self, rid, approve, by):
        self.x("UPDATE reminders SET status=?, approved_by=? WHERE id=? AND status='proposed'",
               "active" if approve else "rejected", by, rid)

    def active_reminders(self):
        return self.q("SELECT * FROM reminders WHERE status='active'")

    # ---- questions: spot repeats by meaning so the 10th answer matches the 1st
    def ask(self, text, v, answer=None, obj=None):
        obj = obj.lower().strip() if obj else None
        rep = self.find_repeat(v, obj)
        qid = self.x("INSERT INTO questions(ts,text,vec,answer,repeat_of,obj) VALUES(?,?,?,?,?,?)", self.now(), text,
                     vec(v), answer, rep["id"] if rep else None, obj)
        return qid, rep

    def find_repeat(self, v, obj=None):
        """Same meaning earlier today (since midnight, at most 24 h), and about the same object ("where are my keys" is
        no repeat of the spectacles). Yesterday's 9 pm question is not today's 8 am one."""
        best, score = None, REPEAT_SIM
        lt = time.localtime(self.now())
        midnight = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
        for r in self.q("SELECT * FROM questions WHERE ts>=? AND repeat_of IS NULL AND obj IS ?",
                        max(midnight, self.now() - REPEAT_WINDOW_H * 3600), obj):
            s = cosine(v, unvec(r["vec"]))
            if s >= score:
                best, score = r, s
        return best

    def last_answer(self, first_id, exclude=None):
        """The newest answered ask of a repeated question (the first one or any repeat of it)."""
        r = self.q("SELECT ts, answer FROM questions WHERE (id=? OR repeat_of=?) AND id IS NOT ? AND answer IS NOT NULL "
                   "ORDER BY ts DESC LIMIT 1", first_id, first_id, exclude)
        return r[0] if r else None

    def set_answer(self, qid, answer):
        self.x("UPDATE questions SET answer=? WHERE id=?", answer, qid)

    def keep_image(self, path, reason, people=()):
        return self.x("INSERT INTO images(ts,path,reason,people) VALUES(?,?,?,?)", self.now(), path, reason, json.dumps(list(people)))
