// Edit before flashing.
#pragma once
#define WIFI_SSID "your-wifi"
#define WIFI_PASS "your-password"
#define HUB_URL "http://192.168.1.10:8000"   // the laptop running `uvicorn yaad.server:app`
#define HUB_KEY "paste-from-yaad-home/key"    // the hub's key: run.sh prints it

#define SNAPSHOT_MS (45 * 1000)              // routine snapshot (owner: every 30-60 s)
#define IDLE_SNAPSHOT_MS (4 * 60 * 1000)     // when nothing changes for a while
#define PENDING_POLL_MS (30 * 1000)          // reminders the hub wants spoken

// wake words: file embedded from main/models/, cutoff, sliding window, name sent to the hub
// cut-offs from wakeword v4 (4.8 h Bengali/Hindi speech): mon 11.8% miss / 1.5 false wakes/h, maa 13.2% / 1.5,
// dida 9.6% / 1.3 (v3 at ~2/h: mon 17.6%, maa 13.2%, dida 9.6%). The hub sends Mon misfires back to sleep.
#define WAKE_WORDS {{mon_start, 0.83f, 5, "mon"}, {maa_start, 0.77f, 5, "maa"}, {dida_start, 0.75f, 5, "dida"}}
#define TENSOR_ARENA 30000
