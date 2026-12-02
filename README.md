# Ekagraha – Real-Time Edge AI Speech Denoiser on ESP32-S3

**Ekagraha** is a real-time, offline AI speech denoising system running on an **ESP32-S3-WROOM-1-N16R8** microcontroller. It captures 16 kHz audio from an **INMP441** I2S MEMS microphone, denoises it in **10 ms causal frames** using a 40.4K-parameter neural network accelerated with ESP32-S3 SIMD, and streams clean digital audio over **USB Audio Class 1.0 (UAC 1.0)** to a smartphone or PC.

## Architecture & DSP Pipeline

- **Framework & Libraries:** ESP-IDF v6.1.1, `espressif/esp-dsp`, `espressif/usb_device_uac`
- **Model:** 40.4K-parameter causal Depthwise-Separable CRN + unidirectional `GRU(52)` + FP32 mask head (`ekagraha_model_data.h`)
  - INT8 backbone weights (41.51 KB) are dequantized once at boot into `alignas(16)` internal SRAM `float` arrays (~160 KB).
  - `dsps_dotprod_f32` SIMD acceleration for `pw_conv2d_1x1`, `GRU(52)`, bottleneck linear projection, and mask head.
- **STFT / iSTFT:** 320-point mixed-radix (`5 × 64`) FFT/IFFT using `dsps_fft2r_fc32` + precomputed twiddle factors, periodic `sqrt(hann)` window, and 160-sample (10 ms) Overlap-Add (OLA).
- **Dual-Core FreeRTOS Split:**
  - **Core 1:** I2S DMA RX + DC blocker + STFT + NN inference + iSTFT/OLA (`ekagraha_dsp_nn_task`).
  - **Core 0:** TinyUSB UAC 1.0 microphone streaming (`"EKAGRAHA AI Mic"`, 16 kHz mono 16-bit PCM) on `GPIO 19` (`D-`) / `GPIO 20` (`D+`).

## Measured On-Device Performance (ESP32-S3 @ 240 MHz)

| Stage | Avg Latency / 10 ms Frame |
| :--- | ---: |
| **STFT (320-pt 5×64 Mixed-Radix)** | ~0.23 ms |
| **NN Inference (40.4K SIMD)** | ~6.24 ms |
| **iSTFT + OLA** | ~0.23 ms |
| **Total Frame Latency** | **~6.70 ms avg** (~7.0 ms max) |

## Hardware Wiring (INMP441 → ESP32-S3)

| INMP441 Pin | ESP32-S3 Pin | Notes |
| :--- | :--- | :--- |
| `SCK` (BCLK) | `GPIO 4` | I2S Bit Clock |
| `WS` (LRCLK) | `GPIO 5` | I2S Word Select |
| `SD` (DOUT) | `GPIO 6` | I2S Data In |
| `L/R` | `GND` | Left channel (`I2S_STD_SLOT_LEFT`) |
| `VDD` | `3.3V` | Power |
| `GND` | `GND` | Common Ground |

## Build & Flash (ESP-IDF v6.1.1)

```powershell
cd C:\Users\visha\Downloads\ekagraha_esp32
idf.py set-target esp32s3
idf.py build
idf.py -p COMx flash monitor
```

*(Replace `COMx` with your ESP32-S3 UART COM port.)*

## Live USB UAC 1.0 Testing

1. Connect the ESP32-S3 **native USB-OTG port (`GPIO 19/20`)** to an Android smartphone (e.g., Redmi Note 5 Pro via USB-OTG adapter) or PC.
2. The device enumerates as **`EKAGRAHA AI Mic`** (16 kHz, 16-bit mono USB microphone).
3. Plug wired earphones into the phone/PC and record or monitor live denoised speech.
