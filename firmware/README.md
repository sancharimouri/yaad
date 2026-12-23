# Yaad wearable firmware (ESP-IDF ≥ 5.3, XIAO ESP32-S3 Sense)

1. Put the trained wake word models in `main/models/` (`mon.tflite`, `maa.tflite`, `dida.tflite` from the Kaggle
   `wakeword` job; retrain for each patient's names).
2. Edit `main/config.h` (Wi-Fi, hub address, cut-offs).
3. `./fetch_mww.sh` (once), then `idf.py set-target esp32s3 && idf.py build flash monitor`

Wiring: MAX98357A BCLK→D1, LRC→D2, DIN→D3, VIN→5V/BAT, GND; push button D0→GND. Camera and PDM mic are on the Sense board.
Wake word engine: [0xD34D/micro_wake_word_standalone](https://github.com/0xD34D/micro_wake_word_standalone) (GPLv3),
so this firmware is GPLv3 too.
