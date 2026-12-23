#!/bin/sh
# Pinned copy of 0xD34D/micro_wake_word_standalone (GPLv3) with one fix: it includes the ESP32-only
# "esp32/rom/crc.h", which doesn't exist for the ESP32-S3; esp_rom_crc.h is the portable header.
set -e
cd "$(dirname "$0")"
D=components/micro_wake_word
[ -d $D ] && exit 0
git clone -q https://github.com/0xD34D/micro_wake_word_standalone.git $D
git -C $D checkout -q dc7b5ebd020b98b26b9a0d7f25cb36619182dd7a
rm -rf $D/.git
sed -i -e "s|#include \"esp32/rom/crc.h\"|#include \"esp_rom_crc.h\"|" -e "s/crc16_le(/esp_rom_crc16_le(/; s/crc16_be(/esp_rom_crc16_be(/" $D/esphome/core/helpers.cpp
sed -i 's|"esp_common"|"esp_common" "esp_rom"|' $D/CMakeLists.txt
