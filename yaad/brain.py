"""Yaad's language model ("Mon"): wake check, keep check, memory extraction, answers.

Talks to a local Ollama server over HTTP (stdlib only). Facts about the patient's life come only from the
diary rows passed in; general knowledge is allowed (owner decision 2026-12-21: no knowledge bubble).
"""
from __future__ import annotations

import json
import re
import time
import urllib.request

LANG = {"bn": "Bengali", "hi": "Hindi", "en": "English"}

PERSONA = ("You are Mon, the voice of Yaad, a calm, warm memory companion for an elderly person living with "
           "dementia in India. You speak simply and kindly, like a patient family member.")


class OllamaChat:
    def __init__(self, url="http://127.0.0.1:11434", model="gemma3n:e4b", timeout=300):
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout
        self.calls = []   # (prompt tokens, prompt secs, output tokens, output secs)

    def __call__(self, system, user, schema=None, temperature=0.0):
        # keep_alive -1: never unload (reloading Gemma on a CPU costs many seconds after each quiet spell);
        # num_ctx 2048 fits every prompt here and halves the KV-cache RAM; num_predict caps runaway replies.
        body = {"model": self.model, "stream": False, "keep_alive": -1,
                "options": {"temperature": temperature, "num_ctx": 2048, "num_predict": 300},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema:
            body["format"] = schema
        if self.model.startswith("qwen3"):
            body["think"] = False
        req = urllib.request.Request(f"{self.url}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t = time.time()
        d = json.load(urllib.request.urlopen(req, timeout=self.timeout))
        self.calls.append((d.get("prompt_eval_count", 0), d.get("prompt_eval_duration", 0) / 1e9,
                           d.get("eval_count", 0), d.get("eval_duration", 0) / 1e9, time.time() - t))
        text = d["message"]["content"]
        return json.loads(text) if schema else text.strip()

    def stats(self):
        pt, ps, ot, os_, wall = (sum(c[i] for c in self.calls) for i in range(5))
        return {"calls": len(self.calls), "avg_wall_s": round(wall / len(self.calls), 2) if self.calls else None,
                "prompt_tok_s": round(pt / ps, 1) if ps else None,
                "gen_tok_s": round(ot / os_, 1) if os_ else None,
                "avg_gen_tokens": round(ot / len(self.calls), 1) if self.calls else None}


def _obj(props, required=None):
    return {"type": "object", "properties": props, "required": required or list(props)}


WAKE_SCHEMA = _obj({"addressed": {"type": "boolean"}})      # no reason field: every token costs ~0.25 s on CPU


def wake_check(chat, transcript, ai_name="Mon"):
    """The wake word fired on a short, common sound. Is someone actually talking TO the assistant?"""
    system = (f"{PERSONA}\nYour name is '{ai_name}' (Bengali: মন, Hindi: मन). That is also an everyday word "
              "('mind/heart' in Bengali and Hindi, e.g. মন খারাপ, मन नहीं करता, a weight unit), and it sounds like "
              "শোন/sun/Monday, so your wake word often fires by mistake. Decide if the speaker is addressing YOU "
              "(calling you by name, asking or telling you something) or just using the word in a sentence.")
    return chat(system, f'Transcript: "{transcript}"\nAnswer as JSON.', WAKE_SCHEMA)


KEEP_SCHEMA = _obj({"keep": {"type": "boolean"}})


def keep_check(chat, utterances, patient):
    """Someone said the patient's name. Is this worth putting in the patient's memory?"""
    system = (f"{PERSONA}\nSomeone just spoke to {patient['name']}. Keep it only if the patient may need it later: "
              "plans, visits, calls, where something was put, medicines, instructions, news about family. "
              "Small talk, offers of tea, comments on the weather, how-are-you, TV volume are NOT kept.")
    return chat(system, _conv(utterances) + "\nAnswer as JSON.", KEEP_SCHEMA)


ITEM = _obj({
    "speaker": {"type": "string"},
    "type": {"type": "string", "enum": ["event", "object_location", "reminder_request", "info"]},
    "summary": {"type": "string"},
    "object": {"type": ["string", "null"]},
    "location": {"type": ["string", "null"]},
    "when": {"type": ["string", "null"]},
    "remind_patient": {"type": "boolean"},
})
EXTRACT_SCHEMA = _obj({"items": {"type": "array", "items": ITEM}})


def extract(chat, utterances, patient, now):
    """Turn what was said into memory items. The recording itself is never kept, only these."""
    system = (f"{PERSONA}\nIt is {now}. Extract what {patient['name']} may need to remember from this "
              "conversation. One item per fact. type: event (visit, call, plan), object_location (where a thing "
              "was put; give object and location in English), reminder_request (something to do regularly or at "
              "a time), info (other useful news). when: an ISO date/time or a short rule like 'daily after "
              "breakfast', else null. summary: one short sentence in English with the speaker's name. speaker: exactly "
              "as written before the colon. "
              "Return an empty list for small talk.")
    return chat(system, _conv(utterances) + "\nAnswer as JSON.", EXTRACT_SCHEMA)


ROUTE_SCHEMA = _obj({
    "intent": {"type": "string", "enum": ["question", "remember", "who_is_this", "find_now", "other"]},
    "object": {"type": ["string", "null"]},
    "lang": {"type": "string", "enum": ["bn", "hi", "en"]},
})


_WAKE_FORMS = {"mon": ("মন", "मन", "mon", "mawn", "মোন")}
_NOT_YOURS = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff]")   # kana, CJK, hangul, cyrillic


# "mon" is also the word for mind: "আমার মন খারাপ" (I feel low), "मन नहीं कर रहा". Words around it that make it the idiom.
_IDIOM_BEFORE = {"আমার", "তোমার", "ওর", "তার", "এর", "ওনার", "মায়ের", "সবার", "मेरा", "मेरे", "तेरा", "उसका", "उसके", "अपना", "my"}
_IDIOM_AFTER = {"খারাপ", "ভালো", "ভাল", "চায়", "চাইছে", "চাইছেনা", "দিয়ে", "খুশি", "নেই", "বসে", "নहीं", "नहीं", "कर",
                "लग", "लगता", "लगा", "खराब", "ख़राब", "भर", "से"}


def addressed_fast(text, ai_name="Mon"):
    """True when the AI name opens the sentence ("মন, ..."), False when it is the word for mind ("আমার মন খারাপ"),
    None when unclear (ask the LLM). Rules, because the LLM got both of these wrong on clear neural-voice audio."""
    forms = _WAKE_FORMS.get(ai_name.lower(), (ai_name.lower(),))
    words = re.findall(r"[\w\u0900-\u0DFF]+", re.sub("[\u0964\u0965]", " ", text.lower()))      # \w alone splits Indic vowel signs (আমার -> আম র)
    hits = [i for i, w in enumerate(words) if w in forms]
    if not hits:
        return None
    nxt = lambda i: words[i + 1] if i + 1 < len(words) else ""
    i = hits[0]
    if i <= 1 and nxt(i) not in _IDIOM_AFTER and not (i and words[0] in _IDIOM_BEFORE):
        return True
    if all((i and words[i - 1] in _IDIOM_BEFORE) or nxt(i) in _IDIOM_AFTER for i in hits):
        return False
    return None


def _swap_script(text, lang):
    """Devanagari and Bengali share the ISCII layout (offset 0x80): fix stray letters (রাहुल -> রাহুল) by codepoint."""
    if lang == "bn":
        return "".join(chr(ord(c) + 0x80) if 0x0901 <= ord(c) <= 0x094D or 0x0966 <= ord(c) <= 0x096F else c for c in text)
    if lang == "hi":
        return "".join(chr(ord(c) - 0x80) if 0x0981 <= ord(c) <= 0x09CD or 0x09E6 <= ord(c) <= 0x09EF else c for c in text)
    return text


def latin_share(text):
    letters = [c for c in text if c.isalpha()]
    return sum(c.isascii() for c in letters) / len(letters) if letters else 0.0


def clean(reply, lang):
    """Small models add translations/transliterations and stray scripts; speak only the first paragraph."""
    reply = reply.strip().split("\n\n")[0].split("\n(")[0]
    if lang != "en":
        reply = re.sub(r"\([^)]*[A-Za-z][^)]*\)", "", reply)
    return re.sub(r"\s{2,}", " ", _swap_script(_NOT_YOURS.sub("", reply), lang)).strip()


def _in_script(chat, system, user, lang, temperature):
    """One retry when a Bengali/Hindi reply has any Latin word (seen: 'গঙ্গা নদী originates in the Himalayas',
    'মিনা তো gerade বলেছে'); stray words left after that are dropped: the bn/hi voice cannot say them anyway."""
    out = clean(chat(system, user, temperature=temperature), lang)
    if lang == "en" or not latin_share(out):
        return out
    # how to write names, or the model swaps them ("lives in Pune" came back as "lives in Rahul"); the example is a
    # place that rarely comes up, because examples get copied into answers
    spell = {"bn": "London = লন্ডন", "hi": "London = लंदन"}.get(lang, "")
    again = clean(chat(system, user + f"\n(Answer only in {LANG.get(lang, lang)} script. Write every name and place in "
                                      f"that script, sounding the same ({spell}); keep each one where it was.)",
                       temperature=temperature), lang)
    out = min((out, again), key=latin_share)
    if len(re.findall(r"[A-Za-z]+", out)) <= 2:          # a stray word or two; more = a real English answer, keep it
        out = re.sub(r"\s{2,}", " ", re.sub(r"[A-Za-z][A-Za-z'’]*", "", out)).replace(" ,", ",").strip()
    return out


_REMEMBER = re.compile(r"মনে রাখ|মনে রেখ|মনে রাখবে|याद रख|remember", re.I)
CONFIRM = {"bn": "ঠিক আছে{call}, মনে রাখলাম।", "hi": "ठीक है{call}, याद रख लिया।", "en": "Okay{call}, I'll remember that."}


SORRY = {"bn": "দুঃখিত, এখন ঠিক ভাবতে পারছি না। একটু পরে আবার বলবেন, বা বাড়ির কাউকে জিজ্ঞেস করুন।",
         "hi": "माफ़ कीजिए, अभी ठीक से सोच नहीं पा रही। थोड़ी देर बाद फिर पूछिए, या घर में किसी से पूछ लीजिए।",
         "en": "Sorry, I can't think clearly right now. Please ask me again in a little while, or ask someone at home."}


def call_name(patient):
    """How Mon addresses the patient; '' until the family has set a name (never say the placeholder 'Patient')."""
    c = (patient.get("address_as") or patient.get("name") or "").strip()
    return "" if c == "Patient" else c


# Household words -> the English names objects are stored under. ponytail: fixed list; let families add words
# in the app when a patient uses their own names for things.
OBJECT_WORDS = {
    "spectacles": ("চশমা", "चश्मा", "ऐनक", "glasses", "spectacles"),
    "keys": ("চাবি", "चाबी", "key"),
    "remote control": ("রিমোট", "रिमोट", "remote"),
    "mobile phone": ("ফোন", "মোবাইল", "फ़ोन", "फोन", "मोबाइल", "phone", "mobile"),
    "pill bottle": ("ওষুধ", "দাওয়াই", "दवा", "दवाई", "गोली", "medicine", "pill"),
    "walking stick": ("লাঠি", "ছড়ি", "লাঠিটা", "छड़ी", "लाठी", "stick", "cane"),
    "wallet": ("মানিব্যাগ", "পার্স", "बटुआ", "पर्स", "wallet", "purse"),
    "umbrella": ("ছাতা", "छाता", "छतरी", "umbrella"),
    "wristwatch": ("ঘড়ি", "घड़ी", "watch"),
    "hearing aid": ("হিয়ারিং", "কানের যন্ত্র", "सुनने की मशीन", "hearing aid"),
    "slipper": ("চটি", "চপ্পল", "चप्पल", "slipper"),
    "handbag": ("ব্যাগ", "थैला", "बैग", "bag"),
}
def object_unheard(text, obj, family_words=None):
    """True when we know the words for `obj` and none of them was said: the model invented the object
    (seen: "...সমতা ... ড্রয়ারে রাখলাম" stored as "the key is in the drawer"). Unknown objects get the benefit."""
    words = _all_words(family_words).get(canonical_object(obj, family_words), ())
    return bool(words) and not any(w.lower() in text.lower() for w in words)


def _all_words(family_words=None):
    """Built-in words plus the family's own, per object (family words add to, never replace, the built-ins)."""
    out = {k: tuple(v) for k, v in OBJECT_WORDS.items()}
    for k, v in (family_words or {}).items():
        out[k] = out.get(k, ()) + tuple(v)
    return out


def canonical_object(obj, family_words=None):
    """The listed name for whatever the model called it: glasses -> spectacles, key -> keys, ঐনক -> spectacles."""
    key = (obj or "").lower().strip().rstrip("s")
    for name, ws in _all_words(family_words).items():
        if key == name.rstrip("s") or any(key == w.lower().rstrip("s") for w in ws):
            return name
    return obj


_WHERE = re.compile(r"কোথায়|কই|কোথা|कहाँ|कहां|किधर|where", re.I)


def where_fast(text, known=(), family_words=None):
    """'আমার চশমা কোথায়?' -> 'spectacles' without an LLM call (~25 s on a CPU). None = let the router decide.
    family_words ({name: words}) are checked first: the family's names for things beat the built-in list."""
    if not _WHERE.search(text):
        return None
    low = text.lower()
    for name, words in (family_words or {}).items():
        if any(w.lower() in low for w in words):
            return name
    for name, words in OBJECT_WORDS.items():
        if any(w in low for w in words):
            for k in known:                       # match the family's spelling (key/keys)
                if k.rstrip("s") == name.rstrip("s"):
                    return k
            return name
    return None


_WHEN = re.compile(r"কি বার|কী বার|কত তারিখ|ক'?টা বাজে|কটা বাজে|কয়টা বাজে|क्या दिन|कौन सा दिन|कौनसा दिन|"
                   r"तारीख|कितने बजे|क्या बजा|what day|what date|what time", re.I)


def when_fast(text):
    """Day/date/time questions are answered from the clock, never from the model's guess.
    'What time is my medicine?' is not a clock question (medicine_fast runs first)."""
    return bool(_WHEN.search(text))


MEDICINE = re.compile(r"ওষুধ|ওষুদ|ট্যাবলেট|বড়ি|দাওয়াই|ইনসুলিন|इंसुलिन|दवा|दवाई|गोली|टैबलेट|"
                      r"medicine|medication|tablet|pill|insulin", re.I)


_ASKS = re.compile(r"\?|কখন|কটায়|ক'টায়|কটা|নাকি|কিনা|(^|\s)(কি|কী)(\s|।|$)|कब|कितने|क्या|(^|\s)(what|when|have i|did i)\b", re.I)


def medicine_fast(text):
    """Medicine-time / 'have I taken it' QUESTIONS: answered from reminders and today's notes. 'Where is my medicine'
    stays an object question; 'I took my tablet' / 'remember…' are statements to store."""
    return bool(MEDICINE.search(text) and _ASKS.search(text)) and not _WHERE.search(text) and not remember_fast(text)


FALL_ASK = {"bn": "আপনি ঠিক আছেন? আমি বাড়ির সবাইকে জানিয়ে দিয়েছি।", "hi": "आप ठीक हैं? मैंने घरवालों को बता दिया है।",
            "en": "Are you all right? I have told the family."}


_DAYS = {"bn": "সোমবার মঙ্গলবার বুধবার বৃহস্পতিবার শুক্রবার শনিবার রবিবার".split(),
         "hi": "सोमवार मंगलवार बुधवार गुरुवार शुक्रवार शनिवार रविवार".split()}
_MONTHS = {"bn": "জানুয়ারি ফেব্রুয়ারি মার্চ এপ্রিল মে জুন জুলাই আগস্ট সেপ্টেম্বর অক্টোবর নভেম্বর ডিসেম্বর".split(),
           "hi": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split()}
_PARTS = {"bn": ("ভোর", "সকাল", "দুপুর", "বিকেল", "সন্ধে", "রাত"), "hi": ("सुबह", "सुबह", "दोपहर", "दोपहर", "शाम", "रात")}


def _digits(n, lang):
    base = {"bn": 0x09E6, "hi": 0x0966}.get(lang)
    return "".join(chr(base + int(d)) for d in str(n)) if base else str(n)


def clock_words(h, m, lang):
    """'08:30' in the patient's words, written by code: the model turned 08:30 into 'eight to half past eight'."""
    part = 0 if h < 6 else 1 if h < 12 else 2 if h < 15 else 3 if h < 17 else 4 if h < 20 else 5
    hh, mm = _digits(h % 12 or 12, lang), _digits(f"{m:02d}", lang)
    if lang == "bn":
        return f"{_PARTS['bn'][part]} {hh}টা {mm} মিনিটে"
    if lang == "hi":
        return f"{_PARTS['hi'][part]} {hh} बजकर {mm} मिनट पर"
    return f"{h % 12 or 12}:{m:02d} {'am' if h < 12 else 'pm'}"


MED_TIME = {"bn": "ওষুধের সময়: {text}, {when}।", "hi": "दवा का समय: {text}, {when}।", "en": "Medicine time: {text}, {when}."}
MED_DAILY = {"bn": "প্রতিদিন {t}", "hi": "रोज़ {t}", "en": "every day at {t}"}
MED_NONE = {"bn": "ওষুধের কোনো সময় এখনও ঠিক করা নেই। বাড়ির কাউকে জিজ্ঞেস করবেন?",
            "hi": "दवा का कोई समय अभी तय नहीं है। घर में किसी से पूछ लें?",
            "en": "No medicine times have been set yet. Shall we ask someone at home?"}
MED_UNKNOWN = {"bn": "আজ ওষুধ খাওয়া হয়েছে কিনা কেউ আমাকে বলেনি, তাই আমি জানি না।",
               "hi": "आज दवा ली या नहीं, यह किसी ने मुझे नहीं बताया, इसलिए मुझे पता नहीं।",
               "en": "Nobody has told me today whether the medicine was taken, so I don't know."}


def say_time(t, lang, call):
    """Date and time in fixed sentences: small models garble numbers ('সকাল ৩টা trece')."""
    h12 = t.hour % 12 or 12
    part = 0 if t.hour < 6 else 1 if t.hour < 12 else 2 if t.hour < 15 else 3 if t.hour < 17 else 4 if t.hour < 20 else 5
    d, y, hh, mm = (_digits(x, lang) for x in (t.day, t.year, h12, f"{t.minute:02d}"))
    if lang == "bn":
        return (f"{call + ', ' if call else ''}আজ {_DAYS['bn'][t.weekday()]}, {d} {_MONTHS['bn'][t.month - 1]} {y}। "
                f"এখন {_PARTS['bn'][part]} {hh}টা বেজে {mm} মিনিট।")
    if lang == "hi":
        return (f"{call + ', ' if call else ''}आज {_DAYS['hi'][t.weekday()]} है, {d} {_MONTHS['hi'][t.month - 1]} {y}। "
                f"अभी {_PARTS['hi'][part]} के {hh} बजकर {mm} मिनट हुए हैं।")
    return f"{call + ', ' if call else ''}today is {t:%A}, {t.day} {t:%B} {t.year}. It is {h12}:{t.minute:02d}."


def remember_fast(text):
    """'মনে রাখো / याद रखना / remember' = store it; the LLM router misfiled these as questions."""
    return bool(_REMEMBER.search(text))


def route(chat, text, known=()):
    """What does the person want from Yaad? object: the thing asked about or to remember, in English."""
    system = (f"{PERSONA}\nClassify what was said to you. question: any question (where is X, did Y come, what day "
              "is it, general questions). remember: they tell you where something was put or ask you to remember "
              "something, or state a fact, instruction or plan for you to keep. who_is_this: they ask who is in front of them. find_now: they ask you to look for an object "
              "right now (search the rooms). other: anything else. object: the physical object involved, in simple "
              "English (e.g. 'spectacles', 'keys'), else null. lang: language spoken.")
    if known:
        system += f"\nKnown objects (use exactly one of these names when it is meant): {', '.join(known)}."
    return chat(system, f'"{text}"\nAnswer as JSON.', ROUTE_SCHEMA)


PLACES = {
    "cupboard": {"bn": "আলমারি", "hi": "अलमारी"}, "almirah": {"bn": "আলমারি", "hi": "अलमारी"},
    "drawer": {"bn": "ড্রয়ার", "hi": "दराज़"}, "sofa": {"bn": "সোফা", "hi": "सोफ़ा"},
    "table": {"bn": "টেবিল", "hi": "मेज़"}, "bed": {"bn": "খাট", "hi": "बिस्तर"},
    "shelf": {"bn": "তাক", "hi": "शेल्फ़"}, "pillow": {"bn": "বালিশ", "hi": "तकिया"},
    "chair": {"bn": "চেয়ার", "hi": "कुर्सी"}, "kitchen": {"bn": "রান্নাঘর", "hi": "रसोई"},
    "bathroom": {"bn": "বাথরুম", "hi": "बाथरूम"}, "living room": {"bn": "বসার ঘর", "hi": "बैठक"},
    "bedroom": {"bn": "শোবার ঘর", "hi": "सोने का कमरा"}, "fridge": {"bn": "ফ্রিজ", "hi": "फ्रिज"},
    "bag": {"bn": "ব্যাগ", "hi": "थैला"}, "window": {"bn": "জানলা", "hi": "खिड़की"},
}


def say_as(chat, message, patient, lang="bn"):
    """Grounded answers: the facts are composed in code; the model only says them warmly in the patient's language."""
    call = call_name(patient) or "dear"
    system = (f"{PERSONA}\nYou are talking to {patient['name']}; call them '{call}'. Say the message below to them in "
              f"{LANG.get(lang, lang)} only, using only {LANG.get(lang, lang)} script (names and places too, never in English letters), in one or two short, gentle "
              "sentences. Keep every fact exactly as given. Add no places, people, times or advice of your own.")
    # glossary only for place words actually in the message: a fixed example list got copied into answers
    # ("আলমারির উপরে রিমোটটা সোফার উপর") and without one, cupboard came out as cloth
    words = [f"{en} = {tr[lang]}" for en, tr in PLACES.items() if lang in tr and re.search(rf"\b{en}s?\b", message, re.I)]   # not "table" in "tablet"
    if words:
        system += " Place words: " + "; ".join(words) + "."
    return _in_script(chat, system, message, lang, 0.2)


def translate(chat, text, lang):
    """The family's own words (a reminder) in the patient's language: no greeting, nothing added."""
    system = (f"Translate the text into {LANG.get(lang, lang)}, using only {LANG.get(lang, lang)} script. Output only the "
              "translation: no greeting, no name, nothing added or left out.")
    return _in_script(chat, system, text, lang, 0.0)


def confidence_words(p):
    """Spoken to the patient as words, never percentages (owner decision 2026-12-21)."""
    return "certain" if p >= 0.9 else "most likely" if p >= 0.6 else "maybe" if p >= 0.3 else "not sure"


def answer(chat, question, diary, patient, now, lang="bn"):
    rows = "\n".join(json.dumps({**r, "certainty": confidence_words(r.get("confidence", 1))}, ensure_ascii=False)
                     for r in diary) or "(nothing recorded)"
    fam = "; ".join(f"{k}: {v}" for k, v in patient.get("family", {}).items())
    call = call_name(patient) or "dear"
    # static part first (Ollama reuses its cache for an identical prefix); the day's notes go in the user turn
    system = (f"{PERSONA}\nYou are talking to {patient['name']}; call them '{call}'. Family: {fam}.\n"
              f"Reply in {LANG.get(lang, lang)} only, using only {LANG.get(lang, lang)} script (names and places too, never in English letters), in one or two short, "
              "gentle sentences.\n"
              "About the patient's own life (where things are, who came, medicines, plans): use ONLY the memory notes "
              "and never invent. Match the note's certainty in plain words ('most likely', 'maybe'); never say a "
              "percentage. If the notes don't have it, say kindly you don't know and offer to ask the family.\n"
              "General questions about the world (rivers, festivals, history, how things work): answer them normally "
              "from your own knowledge.\nIf asked the same thing again, answer just as kindly.")
    return _in_script(chat, system, f"It is {now}.\nMemory notes:\n{rows}\n\n{call} says: {question}", lang, 0.3)


def _conv(utterances):
    return "\n".join(f"{spk}: {text}" for spk, text in utterances)
