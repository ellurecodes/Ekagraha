#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "driver/i2s_std.h"
#include "esp_err.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/ringbuf.h"
#include "freertos/task.h"
#include "usb_device_uac.h"

#include "dsp_stft.h"
#include "ekagraha_model_data.h"
#include "nn_inference.h"

static const char *TAG = "ekagraha";

// INMP441 I2S GPIO Pinout
static constexpr gpio_num_t kI2sBclkPin = GPIO_NUM_4;
static constexpr gpio_num_t kI2sWsPin = GPIO_NUM_5;
static constexpr gpio_num_t kI2sDinPin = GPIO_NUM_6;

static i2s_chan_handle_t s_rx_chan = nullptr;
static RingbufHandle_t s_uac_rb = nullptr;

static CausalStft320 s_stft;
static EkagrahaEngine s_engine;

static float s_dc_prev_x = 0.0f;
static float s_dc_prev_y = 0.0f;

static void init_i2s_inmp441() {
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    ESP_ERROR_CHECK(i2s_new_channel(&chan_cfg, nullptr, &s_rx_chan));

    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(kEkagrahaSampleRate),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = kI2sBclkPin,
            .ws = kI2sWsPin,
            .dout = I2S_GPIO_UNUSED,
            .din = kI2sDinPin,
            .invert_flags = {.mclk_inv = false, .bclk_inv = false, .ws_inv = false},
        },
    };
    std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(s_rx_chan, &std_cfg));
    ESP_ERROR_CHECK(i2s_channel_enable(s_rx_chan));
}

// Core 0 USB Audio Class (UAC 1.0) Microphone IN callback
static esp_err_t uac_input_cb(uint8_t *buf, size_t len, size_t *bytes_read, void *cb_ctx) {
    (void)cb_ctx;
    size_t item_size = 0;
    uint8_t *data = static_cast<uint8_t *>(xRingbufferReceiveUpTo(s_uac_rb, &item_size, 0, len));
    if (data != nullptr && item_size > 0) {
        std::memcpy(buf, data, item_size);
        vRingbufferReturnItem(s_uac_rb, data);
        if (item_size < len) {
            std::memset(buf + item_size, 0, len - item_size);
        }
        *bytes_read = len;
    } else {
        std::memset(buf, 0, len);
        *bytes_read = len;
    }
    return ESP_OK;
}

static void uac_init_task_core0(void *arg) {
    (void)arg;
    uac_device_config_t uac_cfg = {
        .skip_tinyusb_init = false,
        .output_cb = nullptr,
        .input_cb = uac_input_cb,
        .set_mute_cb = nullptr,
        .set_volume_cb = nullptr,
        .cb_ctx = nullptr,
    };
    ESP_ERROR_CHECK(uac_device_init(&uac_cfg));
    ESP_LOGI(TAG, "USB UAC 1.0 Microphone initialized on Core %d (GPIO19/20)", xPortGetCoreID());
    vTaskDelete(nullptr);
}

// Core 1 Real-Time 10 ms DSP + NN Inference Task
static void ekagraha_dsp_nn_task(void *arg) {
    (void)arg;
    static int32_t i2s_raw[kEkagrahaHopLength];
    static float frame_in[kEkagrahaHopLength];
    static float frame_out[kEkagrahaHopLength];
    static int16_t pcm_out[kEkagrahaHopLength];
    static float spec_in_re[kEkagrahaFreqBins];
    static float spec_in_im[kEkagrahaFreqBins];
    static float spec_out_re[kEkagrahaFreqBins];
    static float spec_out_im[kEkagrahaFreqBins];

    int64_t sum_total_us = 0;
    int64_t sum_stft_us = 0;
    int64_t sum_nn_us = 0;
    int64_t sum_istft_us = 0;
    int64_t max_us = 0;
    int frame_cnt = 0;

    ESP_LOGI(TAG, "ekagraha_dsp_nn_task running on Core %d", xPortGetCoreID());

    while (true) {
        size_t bytes_read = 0;
        esp_err_t err = i2s_channel_read(
            s_rx_chan, i2s_raw, sizeof(i2s_raw), &bytes_read, portMAX_DELAY
        );
        if (err != ESP_OK || bytes_read != sizeof(i2s_raw)) {
            continue;
        }

        // Scale 32-bit I2S slot (>> 17) to float [-1, 1] + 1st-order DC blocker
        for (int i = 0; i < kEkagrahaHopLength; ++i) {
            const float x = static_cast<float>(i2s_raw[i] >> 17) / 16384.0f;
            const float y = x - s_dc_prev_x + 0.995f * s_dc_prev_y;
            s_dc_prev_x = x;
            s_dc_prev_y = y;
            frame_in[i] = y;
        }

        const int64_t t0 = esp_timer_get_time();
        s_stft.analyze_frame(frame_in, spec_in_re, spec_in_im);
        const int64_t t1 = esp_timer_get_time();
        s_engine.process_frame(spec_in_re, spec_in_im, spec_out_re, spec_out_im);
        const int64_t t2 = esp_timer_get_time();
        s_stft.synthesize_frame(spec_out_re, spec_out_im, frame_out);
        const int64_t t3 = esp_timer_get_time();

        for (int i = 0; i < kEkagrahaHopLength; ++i) {
            const float clamped = std::max(-1.0f, std::min(1.0f, frame_out[i]));
            pcm_out[i] = static_cast<int16_t>(clamped * 32767.0f);
        }

        xRingbufferSend(s_uac_rb, pcm_out, sizeof(pcm_out), 0);

        const int64_t stft_us = t1 - t0;
        const int64_t nn_us = t2 - t1;
        const int64_t istft_us = t3 - t2;
        const int64_t total_us = t3 - t0;

        sum_stft_us += stft_us;
        sum_nn_us += nn_us;
        sum_istft_us += istft_us;
        sum_total_us += total_us;
        if (total_us > max_us) {
            max_us = total_us;
        }

        if (++frame_cnt >= 200) {  // Every 2.0 seconds (200 * 10 ms)
            ESP_LOGI(
                TAG,
                "10ms Frame Latency | total=%lld us (stft=%lld nn=%lld istft=%lld) | max=%lld us",
                static_cast<long long>(sum_total_us / frame_cnt),
                static_cast<long long>(sum_stft_us / frame_cnt),
                static_cast<long long>(sum_nn_us / frame_cnt),
                static_cast<long long>(sum_istft_us / frame_cnt),
                static_cast<long long>(max_us)
            );
            sum_total_us = 0;
            sum_stft_us = 0;
            sum_nn_us = 0;
            sum_istft_us = 0;
            max_us = 0;
            frame_cnt = 0;
        }
    }
}

extern "C" void app_main(void) {
    s_stft.init();
    s_engine.init();

    s_uac_rb = xRingbufferCreate(4096, RINGBUF_TYPE_BYTEBUF);
    configASSERT(s_uac_rb != nullptr);

    init_i2s_inmp441();

    xTaskCreatePinnedToCore(uac_init_task_core0, "uac_init", 4096, nullptr, 4, nullptr, 0);
    xTaskCreatePinnedToCore(ekagraha_dsp_nn_task, "ekagraha_dsp_nn", 8192, nullptr, 5, nullptr, 1);
}
