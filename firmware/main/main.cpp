// Yaad wearable: Seeed XIAO ESP32-S3 Sense + MAX98357A amp + speaker + push button.
//
// - Wake words run on the board (microWakeWord via 0xD34D/micro_wake_word_standalone, GPLv3): "Mon" + patient's names.
// - On a wake word or the button: send a fresh snapshot (so the hub can see faces), record until ~1.2 s of
//   silence (max 12 s, with 1.5 s of pre-roll), POST it to the hub, play the reply. The hub drops the audio.
// - Routine snapshot every SNAPSHOT_MS; slows to IDLE_SNAPSHOT_MS when the picture stops changing.
// - Polls the hub for reminders to speak.
// - Optional MPU6050: free fall + impact = possible fall -> snapshot, POST /api/wearable/fall, speak the reply.
// Pins: camera = Seeed's XIAO ESP32S3 Sense map; PDM mic CLK 42 / DATA 41; amp BCLK D1(2) LRC D2(3) DIN D3(4);
// button D0(1) to GND; MPU6050 SDA D4(5) SCL D5(6).
#include <cJSON.h>
#include <driver/gpio.h>
#include <driver/i2c_master.h>
#include <driver/i2s_pdm.h>
#include <driver/i2s_std.h>
#include <esp_camera.h>
#include <esp_event.h>
#include <esp_http_client.h>
#include <esp_log.h>
#include <esp_timer.h>
#include <esp_wifi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <nvs_flash.h>
#include <math.h>
#include <string.h>
#include <string>
#include <vector>

#include "config.h"
#include "esphome/components/micro_wake_word/micro_wake_word.h"
#include "esphome/components/microphone/microphone.h"

static const char *TAG = "yaad";
extern const uint8_t mon_start[] asm("_binary_mon_tflite_start");
extern const uint8_t maa_start[] asm("_binary_maa_tflite_start");
extern const uint8_t dida_start[] asm("_binary_dida_tflite_start");

#define SR 16000
#define BUTTON GPIO_NUM_1
#define PREROLL (SR * 3 / 2)

// ---------------- PDM microphone (the XIAO Sense's built-in mic) exposed as an ESPHome Microphone
class PdmMic : public esphome::microphone::Microphone {
 public:
  void start() override {
    if (state_ == esphome::microphone::STATE_RUNNING) return;
    i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    ESP_ERROR_CHECK(i2s_new_channel(&cc, NULL, &rx_));
    i2s_pdm_rx_config_t pc = {
        .clk_cfg = I2S_PDM_RX_CLK_DEFAULT_CONFIG(SR),
        .slot_cfg = I2S_PDM_RX_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {.clk = GPIO_NUM_42, .din = GPIO_NUM_41, .invert_flags = {.clk_inv = false}},
    };
    ESP_ERROR_CHECK(i2s_channel_init_pdm_rx_mode(rx_, &pc));
    ESP_ERROR_CHECK(i2s_channel_enable(rx_));
    state_ = esphome::microphone::STATE_RUNNING;
  }
  void stop() override {
    if (state_ == esphome::microphone::STATE_STOPPED) return;
    i2s_channel_disable(rx_);
    i2s_del_channel(rx_);
    state_ = esphome::microphone::STATE_STOPPED;
  }
  // len and return value in bytes, like ESPHome's I2S microphone. Every sample also lands in the pre-roll ring.
  size_t read(int16_t *buf, size_t len) override {
    size_t got = 0;
    if (i2s_channel_read(rx_, buf, len, &got, pdMS_TO_TICKS(100)) != ESP_OK) return 0;
    for (size_t i = 0; i < got / 2; i++) {
      ring_[head_] = buf[i];
      head_ = (head_ + 1) % PREROLL;
    }
    return got;
  }
  void preroll(std::vector<int16_t> &out) {
    for (size_t i = 0; i < PREROLL; i++) out.push_back(ring_[(head_ + i) % PREROLL]);
  }

 private:
  i2s_chan_handle_t rx_ = nullptr;
  int16_t ring_[PREROLL] = {0};
  size_t head_ = 0;
};

static PdmMic mic;
static esphome::micro_wake_word::MicroWakeWord wake;
static volatile bool g_detected = false;
static volatile bool g_busy = false;     // main task owns the mic while recording
static volatile bool g_fall = false;     // set by the motion task, handled by the main loop
static std::string g_word;
static i2s_chan_handle_t tx;

// ---------------- Wi-Fi
static void wifi_start() {
  ESP_ERROR_CHECK(esp_netif_init());
  ESP_ERROR_CHECK(esp_event_loop_create_default());
  esp_netif_create_default_wifi_sta();
  wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
  ESP_ERROR_CHECK(esp_wifi_init(&cfg));
  wifi_config_t wc = {};
  strncpy((char *)wc.sta.ssid, WIFI_SSID, sizeof(wc.sta.ssid));
  strncpy((char *)wc.sta.password, WIFI_PASS, sizeof(wc.sta.password));
  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wc));
  ESP_ERROR_CHECK(esp_wifi_start());
  esp_wifi_set_ps(WIFI_PS_MIN_MODEM);   // battery: modem sleeps between beacons
  esp_wifi_connect();
}

// ---------------- camera (Seeed XIAO ESP32S3 Sense pin map)
static void camera_start() {
  camera_config_t c = {};
  c.pin_pwdn = -1; c.pin_reset = -1; c.pin_xclk = 10; c.pin_sccb_sda = 40; c.pin_sccb_scl = 39;
  c.pin_d7 = 48; c.pin_d6 = 11; c.pin_d5 = 12; c.pin_d4 = 14; c.pin_d3 = 16; c.pin_d2 = 18; c.pin_d1 = 17; c.pin_d0 = 15;
  c.pin_vsync = 38; c.pin_href = 47; c.pin_pclk = 13;
  c.xclk_freq_hz = 20000000; c.ledc_timer = LEDC_TIMER_0; c.ledc_channel = LEDC_CHANNEL_0;
  c.pixel_format = PIXFORMAT_JPEG; c.frame_size = FRAMESIZE_VGA; c.jpeg_quality = 12; c.fb_count = 1;
  c.fb_location = CAMERA_FB_IN_PSRAM; c.grab_mode = CAMERA_GRAB_LATEST;
  if (esp_camera_init(&c) != ESP_OK) ESP_LOGE(TAG, "camera init failed");
}

// ---------------- speaker
static void speaker_start() {
  i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_1, I2S_ROLE_MASTER);
  ESP_ERROR_CHECK(i2s_new_channel(&cc, &tx, NULL));
  i2s_std_config_t sc = {
      .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SR),
      .slot_cfg = I2S_STD_MSB_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO),
      .gpio_cfg = {.mclk = I2S_GPIO_UNUSED, .bclk = GPIO_NUM_2, .ws = GPIO_NUM_3, .dout = GPIO_NUM_4, .din = I2S_GPIO_UNUSED,
                   .invert_flags = {.mclk_inv = false, .bclk_inv = false, .ws_inv = false}},
  };
  ESP_ERROR_CHECK(i2s_channel_init_std_mode(tx, &sc));
  ESP_ERROR_CHECK(i2s_channel_enable(tx));
}

// ---------------- HTTP helpers
static std::string http_post(const std::string &path, const uint8_t *body, size_t n, const char *type) {
  esp_http_client_config_t c = {};
  std::string url = std::string(HUB_URL) + path;
  c.url = url.c_str();
  c.method = HTTP_METHOD_POST;
  c.timeout_ms = 60000;   // the hub may think for a few seconds on a CPU
  esp_http_client_handle_t h = esp_http_client_init(&c);
  esp_http_client_set_header(h, "Content-Type", type);
  esp_http_client_set_header(h, "X-Yaad-Key", HUB_KEY);
  std::string out;
  if (esp_http_client_open(h, n) == ESP_OK) {
    esp_http_client_write(h, (const char *)body, n);
    esp_http_client_fetch_headers(h);
    char buf[512];
    int r;
    while ((r = esp_http_client_read(h, buf, sizeof(buf))) > 0) out.append(buf, r);
  }
  esp_http_client_cleanup(h);
  return out;
}

static void play_url(const char *path) {     // 16 kHz mono 16-bit WAV from the hub's TTS cache
  esp_http_client_config_t c = {};
  std::string url = std::string(HUB_URL) + path;
  c.url = url.c_str();
  esp_http_client_handle_t h = esp_http_client_init(&c);
  esp_http_client_set_header(h, "X-Yaad-Key", HUB_KEY);
  if (esp_http_client_open(h, 0) == ESP_OK && esp_http_client_fetch_headers(h) >= 0) {
    static uint8_t buf[2048];
    int r, skip = 44;   // WAV header
    size_t w;
    while ((r = esp_http_client_read(h, (char *)buf, sizeof(buf))) > 0) {
      int s = skip > r ? r : skip;
      skip -= s;
      if (r > s) i2s_channel_write(tx, buf + s, r - s, &w, portMAX_DELAY);
    }
  }
  esp_http_client_cleanup(h);
}

static void play_reply(const std::string &json) {
  cJSON *j = cJSON_Parse(json.c_str());
  if (!j) return;
  auto speak = [](cJSON *o) {
    cJSON *a = cJSON_GetObjectItem(o, "audio_url");
    if (cJSON_IsString(a)) play_url(a->valuestring);
  };
  if (cJSON_IsArray(j)) {
    cJSON *it;
    cJSON_ArrayForEach(it, j) speak(it);
  } else {
    speak(j);
  }
  cJSON_Delete(j);
}

static size_t last_jpeg = 0;
static int still = 0;
static void snapshot() {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) return;
  // ponytail: JPEG size as a motion proxy; swap for a frame diff if it skips real changes
  still = (last_jpeg && labs((long)fb->len - (long)last_jpeg) < (long)last_jpeg / 50) ? still + 1 : 0;
  last_jpeg = fb->len;
  http_post("/api/wearable/snapshot", fb->buf, fb->len, "image/jpeg");
  esp_camera_fb_return(fb);
}

// ---------------- record one utterance: pre-roll + until ~1.2 s quiet (max 12 s)
static std::vector<int16_t> record_utterance() {
  std::vector<int16_t> pcm;
  pcm.reserve(SR * 13);
  mic.preroll(pcm);
  int16_t frame[480];                         // 30 ms
  float noise = 300, quiet_ms = 0;
  bool spoke = false;
  for (int ms = 0; ms < 12000; ms += 30) {
    size_t got = mic.read(frame, sizeof(frame)) / 2;
    float e = 0;
    for (size_t i = 0; i < got; i++) e += (float)frame[i] * frame[i];
    e = sqrtf(e / (got ? got : 1));
    pcm.insert(pcm.end(), frame, frame + got);
    if (e > noise * 3) { spoke = true; quiet_ms = 0; }
    else { quiet_ms += 30; noise = 0.95f * noise + 0.05f * e; }
    if (spoke && quiet_ms > 1200) break;
    if (!spoke && ms > 4000) break;           // nobody talked after the wake word
  }
  return pcm;
}

static void on_wake(const std::string &word) {
  g_busy = true;
  vTaskDelay(pdMS_TO_TICKS(30));               // let the wake task finish its current read
  wake.stop();
  mic.start();
  snapshot();                                  // the hub uses it for faces / names
  std::vector<int16_t> pcm = record_utterance();
  std::string reply = http_post("/api/wearable/wake?word=" + word, (const uint8_t *)pcm.data(), pcm.size() * 2,
                                "application/octet-stream");
  play_reply(reply);
  wake.start();
  g_busy = false;
}

// ---------------- fall sensor: MPU6050 at 50 Hz, +-16 g (2048 LSB/g)
static void fall_task(void *) {
  i2c_master_bus_config_t bc = {};
  bc.i2c_port = I2C_NUM_0; bc.sda_io_num = GPIO_NUM_5; bc.scl_io_num = GPIO_NUM_6;
  bc.clk_source = I2C_CLK_SRC_DEFAULT; bc.glitch_ignore_cnt = 7; bc.flags.enable_internal_pullup = true;
  i2c_master_bus_handle_t bus;
  i2c_master_dev_handle_t imu;
  i2c_device_config_t dc = {};
  dc.dev_addr_length = I2C_ADDR_BIT_LEN_7; dc.device_address = 0x68; dc.scl_speed_hz = 400000;
  if (i2c_new_master_bus(&bc, &bus) != ESP_OK || i2c_master_probe(bus, 0x68, 50) != ESP_OK ||
      i2c_master_bus_add_device(bus, &dc, &imu) != ESP_OK) {
    ESP_LOGW(TAG, "no MPU6050: fall alerts off");
    vTaskDelete(NULL);
  }
  const uint8_t wake_cmd[] = {0x6B, 0x00}, range[] = {0x1C, 0x18};   // leave sleep; accel +-16 g
  i2c_master_transmit(imu, wake_cmd, 2, 50);
  i2c_master_transmit(imu, range, 2, 50);
  int free_ms = 0;
  int64_t freefall_at = -1;
  for (;;) {
    uint8_t reg = 0x3B, d[6];
    if (i2c_master_transmit_receive(imu, &reg, 1, d, 6, 50) == ESP_OK) {
      float x = (int16_t)(d[0] << 8 | d[1]) / 2048.0f, y = (int16_t)(d[2] << 8 | d[3]) / 2048.0f,
            z = (int16_t)(d[4] << 8 | d[5]) / 2048.0f, g = sqrtf(x * x + y * y + z * z);
      int64_t now = esp_timer_get_time() / 1000;
      free_ms = g < FALL_FREE_G ? free_ms + 20 : 0;
      if (free_ms >= FALL_FREE_MS) freefall_at = now;
      if (freefall_at >= 0 && now - freefall_at < 1000 && g > FALL_IMPACT_G) {
        ESP_LOGW(TAG, "possible fall (impact %.1f g)", g);
        g_fall = true;
        freefall_at = -1;
      }
    }
    vTaskDelay(pdMS_TO_TICKS(20));
  }
}

struct WW { const uint8_t *model; float cutoff; uint8_t window; const char *name; };

static void wake_task(void *) {
  wake.set_microphone(&mic);
  static const WW words[] = WAKE_WORDS;
  for (const WW &w : words) wake.add_wake_word_model(w.model, w.cutoff, w.window, w.name, TENSOR_ARENA);
  wake.set_features_step_size(10);
  wake.add_detection_callback([](std::string name) { g_word = name; g_detected = true; });
  wake.setup();
  wake.start();
  for (;;) {
    if (!g_detected && !g_busy) wake.loop();
    vTaskDelay(1);
  }
}

extern "C" void app_main(void) {
  nvs_flash_init();
  wifi_start();
  camera_start();
  speaker_start();
  gpio_config_t b = {.pin_bit_mask = 1ULL << BUTTON, .mode = GPIO_MODE_INPUT, .pull_up_en = GPIO_PULLUP_ENABLE,
                     .pull_down_en = GPIO_PULLDOWN_DISABLE, .intr_type = GPIO_INTR_DISABLE};
  gpio_config(&b);
  xTaskCreatePinnedToCore(wake_task, "wake", 8192, NULL, 5, NULL, 1);
  xTaskCreatePinnedToCore(fall_task, "fall", 4096, NULL, 4, NULL, 0);
  int64_t next_snap = 0, next_poll = 0;
  for (;;) {
    int64_t now = esp_timer_get_time() / 1000;
    if (g_detected || gpio_get_level(BUTTON) == 0) {
      std::string word = g_detected ? g_word : "mon";   // the button = talking to Mon
      ESP_LOGI(TAG, "wake: %s", word.c_str());
      on_wake(word);
      g_detected = false;
    }
    if (g_fall) {                                 // picture first, so the family sees the moment
      g_fall = false;
      snapshot();
      play_reply(http_post("/api/wearable/fall", nullptr, 0, "application/octet-stream"));
    }
    if (now >= next_snap) {
      snapshot();
      next_snap = now + (still > 5 ? IDLE_SNAPSHOT_MS : SNAPSHOT_MS);
    }
    if (now >= next_poll) {
      esp_http_client_config_t c = {};
      std::string url = std::string(HUB_URL) + "/api/wearable/pending";
      c.url = url.c_str();
      esp_http_client_handle_t h = esp_http_client_init(&c);
      esp_http_client_set_header(h, "X-Yaad-Key", HUB_KEY);
      std::string out;
      if (esp_http_client_open(h, 0) == ESP_OK && esp_http_client_fetch_headers(h) >= 0) {
        char buf[512];
        int r;
        while ((r = esp_http_client_read(h, buf, sizeof(buf))) > 0) out.append(buf, r);
      }
      esp_http_client_cleanup(h);
      if (out.size() > 2) play_reply(out);
      next_poll = now + PENDING_POLL_MS;
    }
    vTaskDelay(pdMS_TO_TICKS(20));
  }
}
