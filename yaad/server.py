"""Hub HTTP server: the wearable, the phone app and CCTV all talk to this.

    YAAD_HOME=~/yaad-home python -m yaad.server    (run.sh: http on 8000 for the wearable, https on 8443 for phones)

Wearable: POST /api/wearable/snapshot (JPEG body), POST /api/wearable/wake?word=mon (16 kHz PCM16 or WAV body;
optional JPEG in ?img_id from a snapshot just before), POST /api/wearable/fall, GET /api/wearable/pending
(reminders to speak), audio via /audio/<f>.
Phone (PWA at /): ask, diary, approvals, enrolment, reports; answers are pushed on the /ws WebSocket.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import io
import json
import os
import secrets
import time
import wave

import numpy as np
from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import brain, report
from .hub import Hub, valid_schedule
from .memory import Memory

HOME = os.path.expanduser(os.environ.get("YAAD_HOME", "~/yaad-home"))
os.makedirs(HOME, exist_ok=True)
PROFILE = os.path.join(HOME, "patient.json")
SETTINGS = os.path.join(HOME, "settings.json")
DEFAULT_PATIENT = {"name": "Patient", "language": "bn", "ai_name": "Mon", "wake_names": [], "family": {}}


def load(path, default):
    return {**default, **json.load(open(path))} if os.path.exists(path) else dict(default)


def make_hub(models=True):
    patient = load(PROFILE, DEFAULT_PATIENT)
    settings = load(SETTINGS, {"llm_url": os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"),
                               "llm_model": os.environ.get("YAAD_LLM", "gemma3n:e4b"), "cctv": {}})
    kw = {}
    if models:
        from .perception import Faces, Objects, Speech, TextEmbed
        kw = dict(faces=Faces(), objects=Objects(), speech=Speech(os.environ.get("YAAD_ASR", "indic_onnx")),
                  embed=TextEmbed())
    h = Hub(patient, Memory(os.path.join(HOME, "memory.db")), brain.OllamaChat(settings["llm_url"], settings["llm_model"]),
            settings=settings, images_dir=os.path.join(HOME, "images"), **kw)
    for room, url in settings.get("cctv", {}).items():
        h.cctv[room] = rtsp_grabber(url)
    return h


def rtsp_grabber(url):
    """One frame from a camera: rtsp://..., http snapshot/stream URL, or a still image file (tests, demos)."""
    def grab():
        import cv2
        if os.path.isfile(url) and url.lower().endswith((".jpg", ".jpeg", ".png")):
            return cv2.imread(url)
        cap = cv2.VideoCapture(url)
        ok, img = cap.read()
        cap.release()
        return img if ok else None
    return grab


def hub_key():
    """Shared secret for the home network: family phones and the wearable must show it (patient data stays private
    from anyone else on the Wi-Fi). Created once in YAAD_HOME/key; run.sh prints the phone link with it."""
    if os.environ.get("YAAD_KEY"):
        return os.environ["YAAD_KEY"]
    path = os.path.join(HOME, "key")
    if not os.path.exists(path):
        os.makedirs(HOME, exist_ok=True)
        with open(os.open(path, os.O_WRONLY | os.O_CREAT, 0o600), "w") as f:
            f.write(secrets.token_urlsafe(16))
    return open(path).read().strip()


KEY = hub_key()
PRIVATE = ("/api", "/audio", "/images")


def _key_ok(given):
    return bool(given) and secrets.compare_digest(given, KEY)


app = FastAPI(title="Yaad hub")


@app.middleware("http")
async def need_key(request: Request, call_next):
    """The app page itself is public; data needs the key (header from the wearable, cookie from phones).
    Opening /?key=... once on a phone stores the cookie."""
    given = request.headers.get("x-yaad-key") or request.cookies.get("yaad_key") or request.query_params.get("key")
    if request.url.path.startswith(PRIVATE) and not _key_ok(given):
        return JSONResponse({"detail": "Open the link printed by the hub once on this phone (it carries the key)."},
                            status_code=401)
    resp = await call_next(request)
    if _key_ok(request.query_params.get("key")):
        resp.set_cookie("yaad_key", KEY, max_age=10 * 365 * 86400, httponly=True, samesite="strict")
    return resp


HUB: Hub = make_hub(models=os.environ.get("YAAD_NO_MODELS") != "1")
PHONES: set[WebSocket] = set()
PENDING: list[dict] = []           # things the wearable should say next time it asks
LAST_IMG = {}                      # latest wearable snapshot, for wake-ups that need a face


def decode_img(b: bytes):
    import cv2
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "not an image")
    return img


def decode_pcm(b: bytes):
    if b[:4] == b"RIFF":
        with wave.open(io.BytesIO(b)) as w:
            sr, b = w.getframerate(), w.readframes(w.getnframes())
            if sr != 16000:
                import librosa
                return librosa.resample(np.frombuffer(b, np.int16) / 32768.0, orig_sr=sr, target_sr=16000)
    return np.frombuffer(b, np.int16).astype(np.float32) / 32768.0


async def push(out):
    """Send an answer (or a safety alert) to every phone; also queue it for the wearable."""
    if not out or not ("say" in out or out.get("alert")):
        return out
    if out.get("audio"):
        out["audio_url"] = "/audio/" + os.path.basename(out["audio"])
    if out.get("snapshot"):
        out["snapshot_url"] = "/images/" + os.path.basename(out["snapshot"])
    msg = {k: v for k, v in out.items()
           if k in ("say", "lang", "audio_url", "names", "snapshot_url", "certain", "repeat", "heard", "alert")}
    for ws in list(PHONES):
        try:
            await ws.send_json(msg)
        except Exception:
            PHONES.discard(ws)
    return msg


# ---------- wearable
@app.post("/api/wearable/snapshot")
async def snapshot(request: Request, room: str | None = None):
    img = decode_img(await request.body())
    LAST_IMG["img"], LAST_IMG["ts"] = img, time.time()
    out = await asyncio.to_thread(HUB.on_snapshot, img, "camera", room)
    if out.get("alert"):
        await push({"alert": out["alert"], "snapshot": out["snapshot"]})
    return {k: v for k, v in out.items() if k != "snapshot"}


@app.post("/api/wearable/fall")
async def fall():
    """The wearable's motion sensor felt a free fall and an impact; it snaps just before calling this."""
    img = LAST_IMG.get("img") if time.time() - LAST_IMG.get("ts", 0) < 30 else None
    return await push(await asyncio.to_thread(HUB.on_fall, img))


@app.post("/api/wearable/wake")
async def wake(request: Request, word: str = "mon"):
    pcm = decode_pcm(await request.body())
    # the wearable snaps just before recording (up to 12 s + upload), so allow 30 s
    img = LAST_IMG.get("img") if time.time() - LAST_IMG.get("ts", 0) < 30 else None
    out = await asyncio.to_thread(HUB.on_wake, pcm, word, img)
    return (await push(out)) if out and "say" in out else (out or {"sleep": True})


@app.get("/api/wearable/pending")
def pending():
    out = list(PENDING)
    PENDING.clear()
    return out


@app.get("/audio/{name}")
def audio(name: str):
    path = os.path.join(HUB.speech.cache if HUB.speech else HOME, os.path.basename(name))
    if not os.path.exists(path):
        raise HTTPException(404)
    return FileResponse(path, media_type="audio/wav")


# ---------- phone
@app.websocket("/ws")
async def ws(sock: WebSocket):
    if not _key_ok(sock.cookies.get("yaad_key") or sock.query_params.get("key")):
        await sock.close(code=4401)
        return
    await sock.accept()
    PHONES.add(sock)
    try:
        while True:
            await sock.receive_text()
    except WebSocketDisconnect:
        PHONES.discard(sock)


@app.post("/api/ask")
async def ask(text: str = Body(..., embed=True), lang: str | None = Body(None, embed=True)):
    return await push(await asyncio.to_thread(HUB.handle, text, LAST_IMG.get("img"), lang))


@app.post("/api/ask/audio")
async def ask_audio(request: Request):
    pcm = decode_pcm(await request.body())
    text = await asyncio.to_thread(HUB.speech.transcribe, pcm, HUB.lang())
    out = await push(await asyncio.to_thread(HUB.handle, text, LAST_IMG.get("img")))
    return {**out, "heard": text}


@app.get("/api/diary")
def diary(obj: str | None = None):
    return {"diary": HUB.diary(obj), "where": HUB.m.where(obj) if obj else None}


@app.get("/api/people")
def people():
    return [dict(r) for r in HUB.m.q("SELECT p.*, (SELECT count(*) FROM embeddings e WHERE e.person_id=p.id AND kind='face') faces, "
                                     "(SELECT count(*) FROM embeddings e WHERE e.person_id=p.id AND kind='voice') voices FROM people p")]


@app.post("/api/people")
def add_person(name: str = Body(...), relation: str = Body(...), note: str = Body("")):
    pid = HUB.m.add_person(name, relation, note)
    HUB.p.setdefault("family", {})[name] = relation + (f", {note}" if note else "")
    json.dump(HUB.p, open(PROFILE, "w"), ensure_ascii=False, indent=1)
    return {"id": pid}


@app.post("/api/people/{pid}/face")
async def add_face(pid: int, request: Request):
    img = decode_img(await request.body())
    faces = HUB.faces.in_focus(img, HUB.faces.detect(img), 1)
    if not faces:
        raise HTTPException(422, "no face found; try a clearer, front-facing photo")
    HUB.m.add_embedding(pid, "face", HUB.faces.embed(img, faces[0]))
    return {"ok": True}


WAKE_DIR = os.path.join(HOME, "wake_samples")


@app.post("/api/wake_samples/{word}")
async def add_wake_sample(word: str, request: Request):
    """A family member saying a wake word ("Maa") once: kept (with consent, like voice enrolment) to retrain the
    wake word model on real voices. Copy wake_samples/ into the Kaggle `wakeword` job's input."""
    word = "".join(c for c in word.lower() if c.isalnum())[:20]
    pcm = decode_pcm(await request.body())
    if not word or not 0.4 * 16000 <= len(pcm) <= 4 * 16000:
        raise HTTPException(422, "say just the word: 0.4 to 4 seconds")
    d = os.path.join(WAKE_DIR, word)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{int(time.time() * 1000)}.wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes())
    return {"word": word, "count": len(os.listdir(d))}


@app.get("/api/wake_samples")
def wake_samples():
    return {w: len(os.listdir(os.path.join(WAKE_DIR, w))) for w in sorted(os.listdir(WAKE_DIR))} \
        if os.path.isdir(WAKE_DIR) else {}


@app.post("/api/people/{pid}/voice")
async def add_voice(pid: int, request: Request):
    pcm = decode_pcm(await request.body())
    if len(pcm) < 16000 * 3:
        raise HTTPException(422, "record at least 3 seconds")
    HUB.m.add_embedding(pid, "voice", await asyncio.to_thread(HUB.speech.voice, pcm))
    return {"ok": True}


@app.get("/api/objects")
def objects():
    return {s: [dict(r) for r in HUB.m.q("SELECT * FROM objects WHERE status=?", s)] for s in ("listed", "proposed", "candidate")}


@app.post("/api/objects")
def add_object(name: str = Body(...), half_life_h: float = Body(4.0)):
    HUB.m.list_object(name.lower().strip(), half_life_h)
    return {"ok": True}


@app.post("/api/objects/{name}/words")
def object_words(name: str, words: str = Body(..., embed=True)):
    HUB.m.set_words(name, words)
    return {"ok": True}


@app.post("/api/objects/{name}/review")
def review_object(name: str, approve: bool = Body(..., embed=True)):
    HUB.m.x("UPDATE objects SET status=? WHERE name=?", "listed" if approve else "rejected", name)
    return {"ok": True}


@app.get("/api/reminders")
def reminders():
    return [dict(r) for r in HUB.m.q("SELECT * FROM reminders WHERE status IN ('active','proposed') ORDER BY created DESC")]


@app.post("/api/reminders")
def add_reminder(text: str = Body(...), schedule: str = Body(...), by: str = Body(...)):
    if not valid_schedule(schedule):
        raise HTTPException(400, "Pick a time: a reminder without one never rings.")
    return {"id": HUB.m.add_reminder(text, schedule, by)}


@app.post("/api/reminders/{rid}/review")
def review_reminder(rid: int, approve: bool = Body(...), by: str = Body(...), schedule: str | None = Body(None)):
    cur = HUB.m.q("SELECT schedule FROM reminders WHERE id=?", rid)
    if approve and not valid_schedule(schedule or (cur[0]["schedule"] if cur else "")):
        raise HTTPException(400, "Pick a time before approving: a reminder without one never rings.")
    if schedule:
        HUB.m.x("UPDATE reminders SET schedule=? WHERE id=?", schedule, rid)
    HUB.m.review_reminder(rid, approve, by)
    return {"ok": True}


@app.get("/api/images")
def images():
    return [dict(r) | {"url": "/images/" + os.path.basename(r["path"])} for r in HUB.m.q("SELECT * FROM images ORDER BY ts DESC LIMIT 60")]


@app.get("/images/{name}")
def image(name: str):
    return FileResponse(os.path.join(HUB.images_dir, os.path.basename(name)), media_type="image/jpeg")


@app.get("/api/report/{kind}")
def get_report(kind: str, end: str | None = None, simulated: bool = False):
    if kind not in ("weekly", "monthly"):
        raise HTTPException(404)
    out = os.path.join(HOME, f"report_{kind}.pdf")
    report.build(HUB.m, HUB.p, kind, dt.date.fromisoformat(end) if end else dt.date.today(), out, simulated)
    return FileResponse(out, media_type="application/pdf", filename=f"yaad_{kind}_{end or dt.date.today()}.pdf")


@app.get("/api/settings")
def get_settings():
    return {"patient": HUB.p, "settings": {k: v for k, v in HUB.s.items() if not callable(v)}}


@app.post("/api/settings")
def set_settings(patient: dict | None = Body(None), settings: dict | None = Body(None)):
    if patient:
        HUB.p.update(patient)
        json.dump(HUB.p, open(PROFILE, "w"), ensure_ascii=False, indent=1)
    if settings:
        HUB.s.update(settings)
        for room, url in settings.get("cctv", {}).items():
            HUB.cctv[room] = rtsp_grabber(url)
        json.dump({k: v for k, v in HUB.s.items() if not callable(v)}, open(SETTINGS, "w"), indent=1)
    return get_settings()


# ---------- reminders that are due: "daily HH:MM" or an ISO date-time
async def reminder_loop():
    said = set()
    while True:
        now = dt.datetime.now()
        for r in HUB.due_reminders(now):
            try:
                PENDING.append(await push(await asyncio.to_thread(HUB.remind, r)))
            except Exception as e:                       # noqa: BLE001  one bad reminder must not stop the loop
                HUB.m.log("error", where="reminder", id=r["id"], error=repr(e)[:200])
        if now.strftime("%H:%M") == "03:00" and ("mine", now.date()) not in said:   # nightly: suggest routines
            said.add(("mine", now.date()))
            HUB.m.mine_routines()
            prune(HUB.speech.cache if HUB.speech else None, days=30)
            HUB.m.backup(os.path.join(HOME, "backups"))
        await asyncio.sleep(20)


def prune(folder, days):
    """Spoken-answer cache grows ~10 MB a day; files unused for a month go (a repeat simply re-synthesises)."""
    if not folder or not os.path.isdir(folder):
        return 0
    old = time.time() - days * 86400
    gone = [f.path for f in os.scandir(folder) if f.is_file() and f.stat().st_mtime < old]
    for p in gone:
        os.remove(p)
    return len(gone)


async def watch_loop():
    """Room cameras the family chose (settings.watch_rooms) are checked for knives every watch_s seconds, not only
    when someone asks. ponytail: one frame per room per round; a person-on-the-floor check would go here too."""
    while True:
        await asyncio.sleep(HUB.s.get("watch_s", 10))
        for room in [r for r in HUB.s.get("watch_rooms", []) if r in HUB.cctv]:
            try:
                img = await asyncio.to_thread(HUB.cctv[room])
                out = await asyncio.to_thread(HUB.watch, img, room) if img is not None else None
                if out:
                    await push(out)
            except Exception as e:                       # noqa: BLE001  a dead camera must not stop the others
                HUB.m.log("error", where="watch", room=room, error=repr(e)[:200])


@app.on_event("startup")
async def _start():
    asyncio.create_task(reminder_loop())
    asyncio.create_task(watch_loop())
    asyncio.create_task(asyncio.to_thread(_warm))     # load the LLM now, not on the patient's first question


def _warm():
    try:
        HUB.chat("Reply with OK.", "OK?")
    except Exception as e:                               # Ollama not up yet: the first question will load it
        print("LLM warm-up skipped:", e)


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "web"), html=True), name="web")


def serve():
    """Two listeners, one hub: http for the wearable (no TLS on the ESP32), https for phones (browsers only give the
    microphone to https pages). Ctrl-C stops both."""
    import uvicorn

    class Both(uvicorn.Server):
        def handle_exit(self, sig, frame):
            for x in servers:
                x.should_exit = True

    cert, key = os.path.join(HOME, "cert.pem"), os.path.join(HOME, "cert.key")
    servers = [Both(uvicorn.Config(app, host="0.0.0.0", port=int(os.environ.get("YAAD_PORT", 8000))))]
    if os.path.exists(cert) and os.path.exists(key):
        servers.append(Both(uvicorn.Config(app, host="0.0.0.0", port=int(os.environ.get("YAAD_HTTPS_PORT", 8443)),
                                           ssl_certfile=cert, ssl_keyfile=key, lifespan="off")))

    async def run():
        await asyncio.gather(*(x.serve() for x in servers))
    asyncio.run(run())


if __name__ == "__main__":
    serve()
