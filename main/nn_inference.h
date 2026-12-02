#pragma once

#include "ekagraha_model_data.h"

class EkagrahaEngine {
public:
    static constexpr int kC1 = 24;
    static constexpr int kC2 = 32;
    static constexpr int kC3 = 40;
    static constexpr int kF0 = kEkagrahaFreqBins;  // 161
    static constexpr int kF1 = 41;
    static constexpr int kF2 = 11;
    static constexpr int kF3 = 3;
    static constexpr int kGruIn = kC3 * kF3;        // 120
    static constexpr int kGruH = kEkagrahaGruHidden; // 52

    // Dequantizes INT8 weights once into internal SRAM float32 arrays and resets state.
    void init();
    void reset_state();

    // Runs 1 causal 10 ms frame on [161] real/imag arrays.
    void process_frame(const float *in_re, const float *in_im, float *out_re, float *out_im);

private:
    // Persistent causal streaming caches (channel-last [F, C] for enc2/enc3, [2][161] for enc1)
    float enc1_cache_[2 * kF0] = {0.0f};
    float enc2_cache_[kF1 * kC1] = {0.0f};
    float enc3_cache_[kF2 * kC2] = {0.0f};
    float gru_h_[kGruH] = {0.0f};

    // Static channel-last [F, C] activation buffers (zero malloc)
    alignas(16) float buf_e1_[kF1 * kC1] = {0.0f};
    alignas(16) float buf_e2_[kF2 * kC2] = {0.0f};
    alignas(16) float buf_e3_[kF3 * kC3] = {0.0f};
    alignas(16) float buf_gru_in_[kGruIn] = {0.0f};
    alignas(16) float buf_bn_[kF3 * kC3] = {0.0f};
    alignas(16) float buf_up1_[kF2 * kC3] = {0.0f};
    alignas(16) float buf_d3_[kF2 * kC2] = {0.0f};
    alignas(16) float buf_up2_[kF1 * kC2] = {0.0f};
    alignas(16) float buf_d2_[kF1 * kC1] = {0.0f};
    alignas(16) float buf_up3_[kF0 * kC1] = {0.0f};
    alignas(16) float buf_d1_[kF0 * kC1] = {0.0f};
    alignas(16) float buf_dw_[kF0 * kC3] = {0.0f};

    // Boot-time unpacked FP32 weights in internal SRAM (~160 KB total)
    alignas(16) float w_enc1_[480] = {0.0f};
    alignas(16) float w_enc2_dw_[240] = {0.0f};
    alignas(16) float w_enc2_pw_[768] = {0.0f};
    alignas(16) float w_enc3_dw_[320] = {0.0f};
    alignas(16) float w_enc3_pw_[1280] = {0.0f};
    alignas(16) float w_gru_ih_[18720] = {0.0f};
    alignas(16) float w_gru_hh_[8112] = {0.0f};
    alignas(16) float w_bn_proj_[6240] = {0.0f};
    alignas(16) float w_dec3_dw_[200] = {0.0f};
    alignas(16) float w_dec3_pw_[1280] = {0.0f};
    alignas(16) float w_dec2_dw_[160] = {0.0f};
    alignas(16) float w_dec2_pw_[768] = {0.0f};
    alignas(16) float w_dec1_dw_[120] = {0.0f};
    alignas(16) float w_dec1_pw_[576] = {0.0f};

    bool initialized_ = false;
};
