#pragma once

#include <cstdint>
#include "ekagraha_model_data.h"

class CausalStft320 {
public:
    void init();

    // Processes 160 new input samples (10 ms @ 16 kHz) into 161 complex bins.
    void analyze_frame(const float *in_160, float *spec_re_161, float *spec_im_161);

    // Synthesizes 160 denoised output samples via mixed-radix IFFT + sqrt(hann) + OLA.
    void synthesize_frame(const float *spec_re_161, const float *spec_im_161, float *out_160);

private:
    static constexpr int kRadix5 = 5;
    static constexpr int kSubN = 64;

    void fft320_complex(const float *in_re, const float *in_im, float *out_re, float *out_im);

    float prev_in_[kEkagrahaHopLength] = {0.0f};
    float ola_buf_[kEkagrahaHopLength] = {0.0f};
    float win_buf_[kEkagrahaNFft] = {0.0f};

    // Precomputed twiddle tables for 5 x 64 mixed-radix FFT
    float tw320_re_[kRadix5][kSubN] = {{0.0f}};
    float tw320_im_[kRadix5][kSubN] = {{0.0f}};
    float w5_re_[kRadix5][kRadix5] = {{0.0f}};
    float w5_im_[kRadix5][kRadix5] = {{0.0f}};

    // Working buffers for 5 x 64 sub-FFTs
    alignas(16) float sub_fft_[kRadix5][2 * kSubN] = {{0.0f}};
    float fft_in_re_[kEkagrahaNFft] = {0.0f};
    float fft_in_im_[kEkagrahaNFft] = {0.0f};
    float fft_out_re_[kEkagrahaNFft] = {0.0f};
    float fft_out_im_[kEkagrahaNFft] = {0.0f};

    bool initialized_ = false;
};
