"""The hub: turns snapshots, wake-ups and questions into memory and spoken answers.

Every handler returns a dict the server sends on: {"say": text, "lang": .., "audio": wav path, ...}.
Models come from perception.py, prompts from brain.py, storage from memory.py.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time

import numpy as np

from . import brain
from .memory import Memory

class Hub:
    def __init__(self, patient, memory: Memory, chat, faces=None, objects=None, speech=None, embed=None,
                 settings=None, images_dir=None):
        self.p, self.m, self.chat = patient, memory, chat
        self.faces, self.objects, self.speech, self.embed = faces, objects, speech, embed
        self.s = {"announce_names": True, "voice_match": 0.25, "max_speakers": 2, "keep_images_per_day": 6, **(settings or {})}
        self.images_dir = images_dir or os.path.expanduser("~/.cache/yaad/images")
        self.cctv = {}                       # room -> callable returning a BGR frame (RTSP grabber)

    # ---------- helpers
    def now_text(self):
        t = dt.datetime.fromtimestamp(self.m.now())
        return t.strftime("%Y-%m-%d %H:%M, %A")

    def lang(self):
        return self.p.get("language", "bn")

    def speak(self, text, lang=None, **extra):
        lang = lang or self.lang()
        audio = self.speech.say(text, lang) if self.speech else None
        return {"say": text, "lang": lang, "audio": audio, **extra}

    def who(self, img, k=2):
        """Enrolled people in focus (at most k). Unknown faces are never stored."""
        out = []
        for f in self.faces.in_focus(img, self.faces.detect(img), k):
            person, score = self.m.identify("face", self.faces.embed(img, f), self.faces.SAME)
            out.append((person["name"], person["relation"]) if person else (None, None))
        return out

    # ---------- camera (wearable routine snapshot or CCTV frame)
    def on_snapshot(self, img, source="camera", room=None):
        seen = []
        listed = self.m.objects("listed")
        for name, conf, box, where in self.objects.detect(img, listed) if listed else []:
            self.m.saw(name, where, source, confidence=conf, room=room)
            seen.append((name, where))
        if self.s.get("new_objects", True):
            for name in self.objects.detect_any(img)[:10]:
                if name not in listed:
                    self.m.saw(name, None, "camera", confidence=0.3, room=room)
        people = [n for n, _ in self.who(img, k=4) if n] if self.faces else []
        for n in people:
            self.m.log("person_seen", name=n, room=room)
        kept = None
        if people and self._kept_today() < self.s["keep_images_per_day"]:
            kept = self._keep(img, "family together" if len(people) > 1 else f"with {people[0]}", people)
        return {"objects": seen, "people": people, "kept_image": kept}

    def _kept_today(self):
        start = dt.datetime.fromtimestamp(self.m.now()).replace(hour=0, minute=0, second=0).timestamp()
        return len(self.m.q("SELECT 1 FROM images WHERE ts>=?", start))

    def _keep(self, img, reason, people):
        import cv2
        os.makedirs(self.images_dir, exist_ok=True)
        path = os.path.join(self.images_dir, f"{int(self.m.now())}.jpg")
        cv2.imwrite(path, img)
        self.m.keep_image(path, reason, people)
        return path

    # ---------- wake-up: audio after a wake word fired (the recording is dropped after this call)
    def on_wake(self, pcm16k, word, img=None):
        pcm = np.asarray(pcm16k, np.float32)
        if self.speech and not self.speech.speech_segments(pcm):
            self.m.log("wake_silent", word=word)
            return None
        text = self.speech.transcribe(pcm, self.lang())
        ai = word.lower() == self.p.get("ai_name", "mon").lower()
        if ai:
            ai_name = self.p.get("ai_name", "Mon")
            try:
                fast = brain.addressed_fast(text, ai_name)
                if fast is None and (brain.where_fast(text) or brain.when_fast(text)):
                    fast = True     # the detector heard "Mon"; ASR often drops it from "মন, রিমোটটা কোথায়?"
                chk = {"addressed": fast} if fast is not None else brain.wake_check(self.chat, text, ai_name)
            except Exception:                                   # noqa: BLE001  LLM down: answer rather than ignore
                chk = {"addressed": True}
            self.m.log("wake", word=word, addressed=chk["addressed"], text_len=len(text))
            if not chk["addressed"]:
                return {"sleep": True, "heard": text}           # misfire: back to sleep (text shown to family only)
            out = {**self.handle(text, img=img), "heard": text}
            if self.s["announce_names"] and img is not None and self.faces:
                names = [f"{n} ({r})" for n, r in self.who(img) if n]
                if names:
                    out["names"] = names
            return out
        speaker = self.speaker(pcm, img)
        try:
            chk = brain.keep_check(self.chat, [(speaker or "Someone", text)], self.p)
        except Exception as e:                                  # noqa: BLE001  background listening: just log
            self.m.log("error", where="keep_check", error=repr(e)[:200])
            return None
        self.m.log("wake", word=word, keep=chk["keep"], speaker=speaker)
        if not chk["keep"]:
            return None
        items = brain.extract(self.chat, [(speaker or "Someone", text)], self.p, self.now_text()).get("items", [])
        for it in self._heard_only(items, text):
            self.m.note(speaker or "someone", it)
        return {"stored": items, "heard": text, "speaker": speaker}

    def _heard_only(self, items, text):
        """Listed names for objects (the model says "glasses" for spectacles); an object nobody mentioned is not a
        placement (no sighting from a guess)."""
        fw = self.m.object_words()
        for it in items:
            if it.get("object"):
                it = {**it, "object": brain.canonical_object(it["object"], fw)}
                if brain.object_unheard(text, it["object"], fw):
                    it = {**it, "type": "info", "location": None, "object": None}
            yield it

    def speaker(self, pcm, img=None):
        """Enrolled voice; if unknown, the enrolled face in front; None if more than max_speakers talk at once."""
        if self.speech.count_speakers(pcm) > self.s["max_speakers"]:
            self.m.log("speakers_overlap")
            return None
        person, _ = self.m.identify("voice", self.speech.voice(pcm), self.s["voice_match"])
        if person:
            return person["name"]
        if img is not None and self.faces:
            names = [n for n, _ in self.who(img, k=1) if n]
            if names:
                return names[0]
        return None

    # ---------- something said directly to Yaad (after "Mon", the button, or typed in the app)
    def handle(self, text, img=None, lang=None):
        """Never silent: if the thinking part fails (Ollama down, timeout), say so kindly instead of an error."""
        try:
            return self._handle(text, img, lang)
        except Exception as e:                     # noqa: BLE001  the patient must always hear something
            self.m.log("error", where="handle", error=repr(e)[:200])
            lang = lang or self.lang()
            return self.speak(brain.SORRY.get(lang, brain.SORRY["en"]), lang, error=True)

    def _handle(self, text, img=None, lang=None):
        known = self.m.objects() + self.m.objects("candidate")
        hit = brain.where_fast(text, known, self.m.object_words())
        if brain.when_fast(text):
            lang = lang or self.lang()
            t = dt.datetime.fromtimestamp(self.m.now())
            return self.speak(brain.say_time(t, lang, brain.call_name(self.p)), lang)
        r = {"intent": "remember"} if brain.remember_fast(text) else \
            {"intent": "question", "object": hit} if hit else brain.route(self.chat, text, known)
        if r.get("object") and r["intent"] in ("question", "find_now") and self.cctv:
            r["intent"] = "find_now"                 # live CCTV is the only certain answer: look before remembering
        lang = lang or r.get("lang") or self.lang()
        if r["intent"] == "remember":
            items = brain.extract(self.chat, [("Patient", text)], self.p, self.now_text()).get("items", [])
            for it in self._heard_only(items, text):
                self.m.note("patient", it)
            call = brain.call_name(self.p)
            return self.speak(brain.CONFIRM.get(lang, brain.CONFIRM["en"]).format(call=" " + call if call else ""), lang,
                              stored=items)
        if r["intent"] == "who_is_this":
            return self.who_is_this(img, lang)
        if r["intent"] == "find_now" and self.cctv:
            return self.find_now(r.get("object") or text, lang)
        return self.ask(text, lang, obj=r.get("object"))

    def who_is_this(self, img, lang=None):
        """Facts composed here, the model only translates (it added a self-introduction when asked to 'tell')."""
        lang = lang or self.lang()
        found = self.who(img) if img is not None and self.faces else []
        self.m.log("who_is_this", names=[n for n, _ in found], family=[n for n, _ in found if n])
        notes = {r["name"]: r["note"] for r in self.m.q("SELECT name, note FROM people")}
        facts = [f"{n}, your {r}, is in front of you." + (f" {n} {notes[n].strip()[:1].lower()}{notes[n].strip()[1:].rstrip('.')}." if notes.get(n) else "")
                 for n, r in found if n]
        if img is None:
            facts = ["You can't see who it is right now. Ask them to come closer to the camera."]
        elif not facts:
            facts = ["You don't recognise the person in front of you. Gently ask them their name."]
        return self.speak(brain.say_as(self.chat, " ".join(facts), self.p, lang), lang)

    def ask(self, text, lang=None, obj=None):
        lang = lang or self.lang()
        qid, rep = self.m.ask(text, self.embed(text), obj=obj) if self.embed else (None, None)
        if rep and rep["answer"] and not self._news_since(rep["ts"], obj):
            self.m.log("repeat_question", of=rep["id"], hour=dt.datetime.fromtimestamp(self.m.now()).hour)
            self.m.set_answer(qid, rep["answer"])
            return self.speak(rep["answer"], lang, repeat=True)  # same words, same cached audio
        diary = self.diary(obj)
        if obj:
            self.m.asked_about(obj)
            self.m.log("object_question", object=obj, known=bool(self.m.where(obj)))
        reply = brain.say_as(self.chat, self.object_facts(obj), self.p, lang) if obj else \
            brain.answer(self.chat, text, diary, self.p, self.now_text(), lang)
        if qid:
            self.m.set_answer(qid, reply)
        self.m.log("question", hour=dt.datetime.fromtimestamp(self.m.now()).hour, repeat=bool(rep))
        return self.speak(reply, lang, diary=diary)

    def object_facts(self, obj):
        """'Where is X' answered from memory in plain English; the model only translates it (no room to invent)."""
        rows = self.m.where(obj)
        if not rows:
            fam = [r["name"] for r in self.m.q("SELECT name FROM people ORDER BY id LIMIT 2")]
            return f"You don't know where the {obj} is; nobody has seen it or mentioned it lately. " + \
                (f"Offer to ask {' or '.join(fam)}." if fam else "Offer to help look for it.")
        out = []
        for i, r in enumerate(rows):
            place = " ".join(x for x in (r["location"], f"in the {r['room']}" if r["room"] else None) if x) or "somewhere"
            ago = "just now" if r["age_h"] < 0.25 else f"about {round(r['age_h'])} hour(s) ago" if r["age_h"] >= 1 \
                else f"about {round(r['age_h'] * 60)} minutes ago"
            how = {"voice": f"{r['speaker'] or 'someone'} said so", "camera": "the camera saw it there",
                   "cctv": "the room camera sees it there now"}[r["source"]]
            word = {"certain": "almost certainly", "not sure": "possibly"}.get(*[brain.confidence_words(r["confidence"])] * 2)
            out.append(f"{'Otherwise, t' if i else 'T'}he {obj} is {word} {place} "
                       f"({how}, {ago}).")
        return " ".join(out)

    def _news_since(self, ts, obj):
        if obj and self.m.q("SELECT 1 FROM sightings WHERE object=? AND ts>?", obj.lower(), ts):
            return True
        return bool(self.m.q("SELECT 1 FROM notes WHERE ts>?", ts))

    def diary(self, obj=None, hours=48):
        rows = []
        if obj:
            for s in self.m.where(obj):
                rows.append({"time": _t(s["ts"]), "kind": "object", "object": s["object"],
                             "where": " ".join(x for x in (s["location"], f"in the {s['room']}" if s["room"] else None) if x),
                             "source": {"voice": f"{s['speaker'] or 'someone'} said so", "camera": "camera",
                                        "cctv": "seen live on camera"}[s["source"]], "confidence": s["confidence"]})
        for n in self.m.recent_notes(hours):
            if obj and obj.lower() not in (n["summary"] or "").lower():
                continue                                     # object question: only notes about that object
            rows.append({"time": _t(n["ts"]), "kind": n["type"], "note": n["summary"], "when": n["due"], "confidence": 0.95})
        if obj:                                              # visits/reminders only invite the model to guess
            return rows or [{"kind": "no_record", "object": obj,
                             "note": f"Nothing recorded about the {obj}. Say you don't know and offer to ask family."}]
        for v in self.m.q("SELECT ts, data FROM events WHERE kind='person_seen' AND ts>=? GROUP BY json_extract(data,'$.name')",
                          self.m.now() - 24 * 3600):
            rows.append({"time": _t(v["ts"]), "kind": "visit", "who": json.loads(v["data"])["name"], "confidence": 0.9})
        for r in self.m.active_reminders():
            rows.append({"kind": "reminder", "text": r["text"], "schedule": r["schedule"], "confidence": 1.0})
        return rows

    def due_reminders(self, now):
        """Active reminders due this minute, each once."""
        said = self.__dict__.setdefault("_said", set())
        out = []
        for r in self.m.active_reminders():
            key = (r["id"], now.strftime("%Y-%m-%d %H:%M"))
            if _due(r["schedule"], now) and key not in said:
                said.add(key)
                out.append(r)
        return out

    def remind(self, r):
        self.m.log("reminder_said", id=r["id"])
        try:
            text = brain.say_as(self.chat, _remind_text(r), self.p, self.lang())
        except Exception:                                   # noqa: BLE001  LLM down: say the family's own words
            text = r["text"]
        return self.speak(text, reminder=r["id"])

    # ---------- CCTV: look into every room right now (the only certain answer)
    def find_now(self, obj, lang=None):
        hits = []
        for room, grab in self.cctv.items():
            img = grab()
            if img is None:
                continue
            for name, conf, box, where in self.objects.detect(img, [obj]):
                self.m.saw(name, where, "cctv", room=room)
                hits.append({"room": room, "where": where, "conf": conf, "snapshot": self._keep(img, f"found {obj}", [])})
        self.m.log("cctv_search", object=obj, found=len(hits))
        if hits:
            h = max(hits, key=lambda x: x["conf"])
            fact = f"The {obj} is {h['where'] or 'there'} in the {h['room']} right now: the room camera can see it."
            return self.speak(brain.say_as(self.chat, fact, self.p, lang or self.lang()), lang,
                              snapshot=h["snapshot"], certain=True)
        out = self.ask(f"Where is my {obj}?", lang, obj=obj)    # not visible now: fall back to memory, never "not here"
        out["cctv_checked"] = list(self.cctv)
        return out


# ---------- reminders that are due: "daily HH:MM" or an ISO date-time
def _due(schedule, now):
    sch = (schedule or "").strip()
    return (sch.startswith("daily ") and sch[6:11] == now.strftime("%H:%M")) or sch[:16] == now.strftime("%Y-%m-%dT%H:%M")


def _remind_text(r):
    return f"Reminder: {r['text']}"


def _t(ts):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))
