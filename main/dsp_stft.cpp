#include "dsp_stft.h"

#include <cmath>
#include <cstring>
#include "esp_dsp.h"

static constexpr float kTwoPi = 6.28318530717958647692f;
static constexpr float kInvN = 1.0f / static_cast<float>(kEkagrahaNFft);

void CausalStft320::init() {
    if (initialized_) {
        return;
    }
    // Initialize ESP-DSP 64-point complex radix-2 FFT tables
    dsps_fft2r_init_fc32(nullptr, kSubN);

    for (int n1 = 0; n1 < kRadix5; ++n1) {
        for (int k2 = 0; k2 < kSubN; ++k2) {
            const float angle = -kTwoPi * static_cast<float>(n1 * k2) / static_cast<float>(kEkagrahaNFft);
            tw320_re_[n1][k2] = cosf(angle);
            tw320_im_[n1][k2] = sinf(angle);
        }
        for (int k1 = 0; k1 < kRadix5; ++k1) {
            const float angle = -kTwoPi * static_cast<float>(n1 * k1) / static_cast<float>(kRadix5);
            w5_re_[k1][n1] = cosf(angle);
            w5_im_[k1][n1] = sinf(angle);
        }
    }

    std::memset(prev_in_, 0, sizeof(prev_in_));
    std::memset(ola_buf_, 0, sizeof(ola_buf_));
    initialized_ = true;
}

void CausalStft320::fft320_complex(
    const float *in_re,
    const float *in_im,
    float *out_re,
    float *out_im
) {
    // Stage 1: 5 independent 64-point FFTs via ESP-DSP dsps_fft2r_fc32
    for (int n1 = 0; n1 < kRadix5; ++n1) {
        float *buf = sub_fft_[n1];
        for (int n2 = 0; n2 < kSubN; ++n2) {
            const int src = 5 * n2 + n1;
            buf[2 * n2] = in_re[src];
            buf[2 * n2 + 1] = in_im[src];
        }
        dsps_fft2r_fc32(buf, kSubN);
        dsps_bit_rev_fc32(buf, kSubN);
    }

    // Stage 2: Twiddle multiply W_320^(n1*k2) + 5-point DFT across n1
    for (int k2 = 0; k2 < kSubN; ++k2) {
        float t_re[kRadix5];
        float t_im[kRadix5];

        // n1 = 0 has twiddle = 1 + 0j
        t_re[0] = sub_fft_[0][2 * k2];
        t_im[0] = sub_fft_[0][2 * k2 + 1];

        for (int n1 = 1; n1 < kRadix5; ++n1) {
            const float xr = sub_fft_[n1][2 * k2];
            const float xi = sub_fft_[n1][2 * k2 + 1];
            const float wr = tw320_re_[n1][k2];
            const float wi = tw320_im_[n1][k2];
            t_re[n1] = xr * wr - xi * wi;
            t_im[n1] = xr * wi + xi * wr;
        }

        for (int k1 = 0; k1 < kRadix5; ++k1) {
            float sum_re = t_re[0];
            float sum_im = t_im[0];
            for (int n1 = 1; n1 < kRadix5; ++n1) {
                const float wr = w5_re_[k1][n1];
                const float wi = w5_im_[k1][n1];
                sum_re += t_re[n1] * wr - t_im[n1] * wi;
                sum_im += t_re[n1] * wi + t_im[n1] * wr;
            }
            const int k = k1 * kSubN + k2;
            out_re[k] = sum_re;
            out_im[k] = sum_im;
        }
    }
}

void CausalStft320::analyze_frame(const float *in_160, float *spec_re_161, float *spec_im_161) {
    for (int n = 0; n < kEkagrahaHopLength; ++n) {
        fft_in_re_[n] = prev_in_[n] * kEkagrahaSqrtHannWindow[n];
        fft_in_re_[n + kEkagrahaHopLength] = in_160[n] * kEkagrahaSqrtHannWindow[n + kEkagrahaHopLength];
        prev_in_[n] = in_160[n];
    }
    std::memset(fft_in_im_, 0, sizeof(fft_in_im_));

    fft320_complex(fft_in_re_, fft_in_im_, fft_out_re_, fft_out_im_);

    std::memcpy(spec_re_161, fft_out_re_, sizeof(float) * kEkagrahaFreqBins);
    std::memcpy(spec_im_161, fft_out_im_, sizeof(float) * kEkagrahaFreqBins);
}

void CausalStft320::synthesize_frame(const float *spec_re_161, const float *spec_im_161, float *out_160) {
    // IFFT(X) = conj(FFT(conj(X))) / 320
    fft_in_re_[0] = spec_re_161[0];
    fft_in_im_[0] = 0.0f;
    fft_in_re_[kEkagrahaFreqBins - 1] = spec_re_161[kEkagrahaFreqBins - 1];
    fft_in_im_[kEkagrahaFreqBins - 1] = 0.0f;

    for (int k = 1; k < kEkagrahaFreqBins - 1; ++k) {
        const float re = spec_re_161[k];
        const float im = spec_im_161[k];
        fft_in_re_[k] = re;
        fft_in_im_[k] = -im;  // conjugate input
        fft_in_re_[kEkagrahaNFft - k] = re;
        fft_in_im_[kEkagrahaNFft - k] = im;
    }

    fft320_complex(fft_in_re_, fft_in_im_, fft_out_re_, fft_out_im_);

    for (int n = 0; n < kEkagrahaNFft; ++n) {
        win_buf_[n] = fft_out_re_[n] * kInvN * kEkagrahaSqrtHannWindow[n];
    }

    for (int n = 0; n < kEkagrahaHopLength; ++n) {
        out_160[n] = ola_buf_[n] + win_buf_[n];
        ola_buf_[n] = win_buf_[n + kEkagrahaHopLength];
    }
}
