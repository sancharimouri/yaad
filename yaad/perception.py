"""Model wrappers for the hub. Heavy imports happen on first use, so the rest of the hub imports without them.

Faces: OpenCV YuNet + SFace (opencv_zoo). Objects: Ultralytics YOLOE with Yaad's words (prompt-free model for new
objects). Speech: Silero VAD, ASR (IndicConformer or faster-whisper), SpeechBrain ECAPA voices, Meta MMS-TTS.
Text embeddings for repeated questions: multilingual E5. Everything runs on CPU.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from functools import cached_property

import numpy as np

MODELS = os.environ.get("YAAD_MODELS", os.path.expanduser("~/.cache/yaad"))
ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
ANCHORS = ["table", "bed", "sofa", "chair", "shelf", "cupboard", "drawer", "desk", "television", "sink", "almirah",
           "dressing table", "windowsill", "refrigerator", "counter"]


def fetch(url, name):
    os.makedirs(MODELS, exist_ok=True)
    path = os.path.join(MODELS, name)
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


class Faces:
    """detect(img) -> list of (box xywh, landmarks row); embed(img, face) -> 128-d vector."""
    SAME = 0.363          # SFace cosine threshold from OpenCV; tuned by vision-bench on LFW

    @cached_property
    def det(self):
        import cv2
        return cv2.FaceDetectorYN.create(fetch(f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx", "yunet.onnx"),
                                         "", (320, 320), 0.7)

    @cached_property
    def rec(self):
        import cv2
        return cv2.FaceRecognizerSF.create(fetch(f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
                                                 "sface.onnx"), "")

    def detect(self, img):
        self.det.setInputSize((img.shape[1], img.shape[0]))
        _, faces = self.det.detect(img)
        return [] if faces is None else list(faces)

    def embed(self, img, face):
        return self.rec.feature(self.rec.alignCrop(img, face)).flatten().tolist()

    @staticmethod
    def in_focus(img, faces, k=2):
        """The k faces the camera is pointed at: biggest and nearest the centre first."""
        cx, cy = img.shape[1] / 2, img.shape[0] / 2
        score = lambda f: f[2] * f[3] / (1 + ((f[0] + f[2] / 2 - cx) ** 2 + (f[1] + f[3] / 2 - cy) ** 2) ** 0.5 / cx)  # noqa: E731
        return sorted(faces, key=score, reverse=True)[:k]


class Objects:
    """Open-vocabulary detector prompted with the patient's object list + furniture anchors for 'where'."""

    def __init__(self, weights="yoloe-11m-seg.pt", conf=0.2):   # vision-bench: 11m recall 0.55 @ 2% false alarms
        self.weights, self.conf, self._names, self._m = weights, conf, None, None

    def model(self, names):
        from ultralytics import YOLOE
        if self._m is None:
            self._m = YOLOE(os.path.join(MODELS, self.weights) if os.path.exists(os.path.join(MODELS, self.weights))
                            else self.weights)
        if names != self._names:
            self._m.set_classes(names, self._m.get_text_pe(names))
            self._names = names
        return self._m

    def detect(self, img, objects):
        names = list(objects) + [a for a in ANCHORS if a not in objects]
        r = self.model(names).predict(img, conf=self.conf, verbose=False, device="cpu")[0]
        dets = [(names[int(c)], float(s), b.tolist()) for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
        found = [d for d in dets if d[0] in objects]
        anchors = [d for d in dets if d[0] not in objects]
        return [(name, conf, box, place(box, anchors)) for name, conf, box in found]

    @cached_property
    def free(self):
        """Prompt-free YOLOE (~4.5k everyday classes) for objects nobody listed yet."""
        from ultralytics import YOLOE
        return YOLOE("yoloe-11s-seg-pf.pt")

    def detect_any(self, img, conf=0.35):
        r = self.free.predict(img, conf=conf, verbose=False, device="cpu")[0]
        return sorted({self.free.names[int(c)] for c in r.boxes.cls})


def place(box, anchors):
    """'on the table' / 'near the bed' from the furniture the object sits on or next to."""
    x = (box[0] + box[2]) / 2
    y = box[3]
    best, dist = None, 1e9
    for name, _, a in anchors:
        if a[0] <= x <= a[2] and a[1] <= y <= a[3] + 0.1 * (a[3] - a[1]):
            return f"on the {name}"
        d = ((x - (a[0] + a[2]) / 2) ** 2 + (y - (a[1] + a[3]) / 2) ** 2) ** 0.5
        if d < dist:
            best, dist = name, d
    return f"near the {best}" if best else None


class Speech:
    """VAD, speech-to-text, speaker embeddings, text-to-speech (with an on-disk cache: the 10th repeat is instant)."""

    def __init__(self, asr="indic_onnx", cache=os.path.join(MODELS, "tts_cache")):
        self.asr_backend, self.cache = asr, cache
        self._asr, self._tts = {}, {}

    @cached_property
    def vad(self):
        from silero_vad import load_silero_vad
        return load_silero_vad(onnx=True)   # the TorchScript model needs torch.jit.load, gone in new PyTorch

    def speech_segments(self, pcm16k):
        from silero_vad import get_speech_timestamps
        import torch
        return get_speech_timestamps(torch.tensor(pcm16k, dtype=torch.float32), self.vad, sampling_rate=16000)

    def transcribe(self, pcm16k, lang="bn"):
        if self.asr_backend == "whisper" or lang == "en":
            if "whisper" not in self._asr:
                from faster_whisper import WhisperModel
                self._asr["whisper"] = WhisperModel(os.environ.get("YAAD_WHISPER", "small"), device="cpu",
                                                    compute_type="int8", cpu_threads=4)
            segs, _ = self._asr["whisper"].transcribe(np.asarray(pcm16k, np.float32), language=lang, beam_size=1)
            return " ".join(s.text for s in segs).strip()
        if lang not in self._asr:
            self._asr[lang] = IndicCTC(os.path.join(MODELS, f"asr_{lang}"))
        return self._asr[lang](pcm16k)

    @cached_property
    def ecapa(self):
        from speechbrain.inference.speaker import EncoderClassifier
        return EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cpu"},
                                              savedir=os.path.join(MODELS, "ecapa"))

    def voice(self, pcm16k):
        import torch
        return self.ecapa.encode_batch(torch.tensor(np.asarray(pcm16k, np.float32))[None]).flatten().tolist()

    def count_speakers(self, pcm16k, win=2.0, hop=1.0, same=0.45, support=2):
        """Number of different voices taking turns in a clip: ECAPA on 2 s windows, online centroid clustering,
        clusters backed by fewer than `support` windows dropped as noise. Calibrated on FLEURS Bengali voices
        (perception-check v2): 1 voice -> 1 and 2 voices in turn -> <=2 in 100% of 25 cases each.
        ponytail: cannot see 3 people talking AT ONCE (a mixture forms one cluster); needs an overlap model
        (pyannote/segmentation-3.0 is gated on HF)."""
        a = np.asarray(pcm16k, np.float32)
        w, h = int(win * 16000), int(hop * 16000)
        cents, n = [], []
        for i in range(0, max(1, len(a) - w + 1), h):
            seg = a[i:i + w]
            if np.sqrt(np.mean(seg ** 2)) < 0.01:          # skip silence
                continue
            v = np.asarray(self.voice(seg), np.float32)
            v /= np.linalg.norm(v) + 1e-9
            sims = [float(v @ (c / np.linalg.norm(c))) for c in cents]
            k = int(np.argmax(sims)) if sims else -1
            if k >= 0 and sims[k] >= same:
                cents[k] += v
                n[k] += 1
            else:
                cents.append(v.copy())
                n.append(1)
        return max(1, sum(x >= support for x in n)) if n else 0

    def say(self, text, lang="bn"):
        """Returns a 16 kHz wav path. Same text -> same file (repeated answers cost nothing)."""
        os.makedirs(self.cache, exist_ok=True)
        path = os.path.join(self.cache, hashlib.sha1(f"{lang}|{text}".encode()).hexdigest()[:16] + ".wav")
        if os.path.exists(path):
            os.utime(path)                    # still in use: keeps it past the monthly clean-up
            return path
        import soundfile as sf
        import torch
        code = {"bn": "ben", "hi": "hin", "en": "eng"}[lang]
        if code not in self._tts:
            from transformers import AutoTokenizer, VitsModel
            self._tts[code] = (AutoTokenizer.from_pretrained(f"facebook/mms-tts-{code}"),
                               VitsModel.from_pretrained(f"facebook/mms-tts-{code}").eval())
        tok, m = self._tts[code]
        with torch.no_grad():
            wav = m(**tok(text, return_tensors="pt")).waveform[0].numpy()
        sf.write(path, wav, m.config.sampling_rate, subtype="PCM_16")   # the wearable streams 16 kHz PCM16 after a 44-byte header
        return path


class IndicCTC:
    """AI4Bharat IndicConformer exported to ONNX (CTC head, audio frontend inside the graph; kaggle/jobs/asr_export.py).
    Input: 16 kHz mono float audio. Greedy CTC over this language's slice of the multilingual vocabulary."""

    def __init__(self, model_dir, threads=4):
        import json
        import onnxruntime as ort
        cfg = json.load(open(os.path.join(model_dir, "model_config.json")))
        self.id2tok = json.load(open(os.path.join(model_dir, "tokenizer", "id2token.json"), encoding="utf-8"))
        self.blank, self.off = cfg["blank_id"], cfg.get("token_offset", 0)
        self.n = cfg.get("lang_vocab_size", 256)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        name = next(f for f in ("model_cpu_int8.onnx", "model_fp32.onnx") if os.path.exists(os.path.join(model_dir, f)))
        self.sess = ort.InferenceSession(os.path.join(model_dir, name), so, providers=["CPUExecutionProvider"])

    def __call__(self, pcm16k, chunk_s=30):
        a = np.asarray(pcm16k, np.float32)
        return " ".join(self._one(a[i:i + chunk_s * 16000]) for i in range(0, max(1, len(a)), chunk_s * 16000)).strip()

    def _one(self, a):
        logp, n = self.sess.run(["log_probs", "encoded_length"],
                                {"audio_signal": a[None], "audio_length": np.array([len(a)], np.int64)})
        ids, out, prev = logp[0, :int(n[0])].argmax(-1), [], -1
        for t in map(int, ids):
            if t != self.blank and t != prev and self.off < t < self.off + self.n:   # off = <unk>
                out.append(self.id2tok.get(str(t), ""))
            prev = t
        return "".join(out).replace("\u2581", " ").strip()


class TextEmbed:
    """Multilingual sentence vectors (Bengali/Hindi/English) for spotting the same question asked again."""

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")

    def __call__(self, text):
        return self.model.encode("query: " + text, normalize_embeddings=True).tolist()
