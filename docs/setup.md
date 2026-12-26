# Setting up Yaad

Four parts: the **hub** (a laptop at home, does all the thinking, fully offline once set up), the **phone app**
(family and carers), the **wearable** (camera, microphone, speaker), and optional **room cameras** (CCTV).

## 1. Hub laptop

Needs Linux (or WSL), **~15 GB free disk** (Gemma 3n E4B alone is 9.7 GB in Ollama) and **16 GB RAM** (the model
plus ~3.5 GB for speech, vision and the server). A GPU with 8 GB+ VRAM makes answers 2–6 s instead of 20–75 s on a
4-core CPU (measured on Kaggle: T4 vs CPU). Setup takes ~4 minutes on a fast connection.

```sh
./setup.sh      # once, online: Python packages, Ollama + Gemma 3n E4B, every model downloaded
./run.sh        # every day: starts the hub on port 8000
```

Everything Yaad remembers is in `~/yaad-home/memory.db`; a copy is made every night at 03:00 in
`~/yaad-home/backups/` (last 7 days). To move to a new laptop, copy the whole `~/yaad-home` folder.

Speech recognition models (`asr_bn/`, `asr_hi/`, ~400 MB) come from the Kaggle job `yaad-asr-export`.
`setup.sh` fetches them with the `kaggle` command if it is logged in as that account; otherwise copy the two folders
into `~/.cache/yaad/` by hand.

## 2. Phone app

On a phone on the same Wi-Fi, open the link `./run.sh` prints (`https://<laptop IP>:8443/?key=…`) once, then
"Add to Home screen". The hub makes its own certificate, so the phone warns the first time: tap Advanced → Proceed.
It has to be the https link: browsers block the microphone (hold to speak, voice recording) on plain http. The key keeps the diary private from everyone else on the Wi-Fi; it lives in
`~/yaad-home/key` (delete the file and restart to change it, then reconnect each phone). Tabs:

- **Today**: what Yaad remembers (where things are, who came, notes), find an object, kept photos.
- **Ask**: type or hold to speak, as the patient would.
- **Approve**: reminders Yaad suggests (nothing is reminded until a person approves it; each needs a clock time,
  since "after breakfast" alone can never ring), new objects it noticed,
  and the objects list. Under each object, write the words the family uses for it ("চশমা, ঐনক"): Yaad then
  understands "where is my ঐনক" instantly.
- **People**: add each family member with a photo (face) and a 5-second voice recording.
- **Reports**: weekly and monthly PDFs for the doctor. **Settings**: language, saying names on wake, room cameras,
  and the rooms to watch for knives all the time.
- **Alerts** (red, with the camera picture): a possible fall (wearable motion sensor) or a knife in view of the
  wearable or a watched room camera. They reach phones that have the app open.

## 3. Wearable (Seeed XIAO ESP32-S3 Sense)

Parts: XIAO ESP32-S3 Sense (camera + microphone on board), MAX98357A amplifier, small 4–8 Ω speaker, push button,
1000 mAh LiPo, and optionally an MPU6050 motion sensor for fall alerts (without it, no fall alerts).

| From | To |
|---|---|
| MAX98357A BCLK | D1 (GPIO2) |
| MAX98357A LRC | D2 (GPIO3) |
| MAX98357A DIN | D3 (GPIO4) |
| MAX98357A VIN / GND | 5V (or BAT) / GND |
| Button | D0 (GPIO1) and GND |
| MPU6050 SDA / SCL (optional) | D4 (GPIO5) / D5 (GPIO6) |
| MPU6050 VCC / GND | 3V3 / GND |

Flash (ESP-IDF ≥ 5.3):

```sh
cd firmware
# edit main/config.h: WIFI_SSID, WIFI_PASS, HUB_URL (the laptop's IP), HUB_KEY (from ~/yaad-home/key)
./fetch_mww.sh
idf.py set-target esp32s3 && idf.py build flash monitor
```

Fall thresholds are in `main/config.h` (`FALL_*`): check on the real board that sitting down hard on a sofa does
not trigger.

It listens for "Mon", "Maa" and "Dida" on the board itself and only sends audio after a wake word or the button.
The hub turns that audio into text and keeps only the text.

## 4. Room cameras (optional)

In Settings, one line per room: `living room = rtsp://user:pass@192.168.1.20/stream`. With cameras, "where is my X"
checks the rooms live first; that is the only time Yaad answers with certainty.

## 5. A new patient

1. Settings: patient's name, how the family addresses them (e.g. "মা"), language.
2. People: every family member, with photo and voice.
3. Approve → objects: the things that go missing, with the family's words for them.
4. Wake words: the patient's names ("Maa", "Dida") are trained models. In People → "Wake words in your voices",
   each family member records each name (and "Mon") a few times. The recordings are saved in
   `~/yaad-home/wake_samples/` for retraining; put the new `.tflite` files in `firmware/main/models/` and reflash.
