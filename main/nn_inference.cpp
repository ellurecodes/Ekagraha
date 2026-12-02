#include "nn_inference.h"

#include <cmath>
#include <cstring>
#include "esp_dsp.h"

namespace {

inline float relu6(float x) {
    if (x < 0.0f) return 0.0f;
    if (x > 6.0f) return 6.0f;
    return x;
}

inline float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void unpack_int8_weights(const int8_t *src, float scale, float *dst, int count) {
    for (int i = 0; i < count; ++i) {
        dst[i] = static_cast<float>(src[i]) * scale;
    }
}

// enc1: [2, 161] -> [41, 24] (channel-last output)
void causal_conv2d_enc1_fc(
    const float *cache_prev,
    const float *curr_in,
    const float *w,
    const float *bias,
    float *out_fc
) {
    constexpr int in_c = 2;
    constexpr int in_f = EkagrahaEngine::kF0;
    constexpr int out_c = EkagrahaEngine::kC1;
    constexpr int out_f = EkagrahaEngine::kF1;

    for (int of = 0; of < out_f; ++of) {
        const int f_base = of * 4 - 2;
        float *pout = out_fc + of * out_c;
        for (int oc = 0; oc < out_c; ++oc) {
            float acc = bias[oc];
            for (int ic = 0; ic < in_c; ++ic) {
                const float *p0 = cache_prev + ic * in_f;
                const float *p1 = curr_in + ic * in_f;
                const float *pw = w + ((oc * in_c + ic) * 2) * 5;
                for (int kf = 0; kf < 5; ++kf) {
                    const int fi = f_base + kf;
                    if (fi >= 0 && fi < in_f) {
                        acc += p0[fi] * pw[kf] + p1[fi] * pw[5 + kf];
                    }
                }
            }
            pout[oc] = relu6(acc);
        }
    }
}

// Causal DW conv in channel-last [F, C] layout
void causal_dw_conv2d_t2_k5_s4_fc(
    const float *cache_prev_fc,
    const float *curr_in_fc,
    int channels,
    int in_f,
    int out_f,
    const float *w,
    const float *bias,
    float *out_fc
) {
    for (int of = 0; of < out_f; ++of) {
        const int f_base = of * 4 - 2;
        float *pout = out_fc + of * channels;
        for (int c = 0; c < channels; ++c) {
            pout[c] = bias[c];
        }
        for (int kf = 0; kf < 5; ++kf) {
            const int fi = f_base + kf;
            if (fi >= 0 && fi < in_f) {
                const float *p0 = cache_prev_fc + fi * channels;
                const float *p1 = curr_in_fc + fi * channels;
                for (int c = 0; c < channels; ++c) {
                    const float *pw = w + c * 10;
                    pout[c] += p0[c] * pw[kf] + p1[c] * pw[5 + kf];
                }
            }
        }
        for (int c = 0; c < channels; ++c) {
            pout[c] = relu6(pout[c]);
        }
    }
}

void dw_conv2d_t1_k5_s1_fc(
    const float *in_fc,
    int channels,
    int freq,
    const float *w,
    const float *bias,
    float *out_fc
) {
    for (int f = 0; f < freq; ++f) {
        float *pout = out_fc + f * channels;
        for (int c = 0; c < channels; ++c) {
            pout[c] = bias[c];
        }
        for (int kf = 0; kf < 5; ++kf) {
            const int fi = f + kf - 2;
            if (fi >= 0 && fi < freq) {
                const float *pin = in_fc + fi * channels;
                for (int c = 0; c < channels; ++c) {
                    pout[c] += pin[c] * w[c * 5 + kf];
                }
            }
        }
        for (int c = 0; c < channels; ++c) {
            pout[c] = relu6(pout[c]);
        }
    }
}

// SIMD 1x1 pointwise conv in channel-last [F, C] layout using dsps_dotprod_f32
void pw_conv2d_1x1_fc_simd(
    const float *in_fc,
    int in_c,
    int out_c,
    int freq,
    const float *w_oc_ic,
    const float *bias,
    float *out_fc
) {
    for (int f = 0; f < freq; ++f) {
        const float *pin = in_fc + f * in_c;
        float *pout = out_fc + f * out_c;
        for (int oc = 0; oc < out_c; ++oc) {
            float acc = 0.0f;
            dsps_dotprod_f32(pin, w_oc_ic + oc * in_c, &acc, in_c);
            pout[oc] = relu6(acc + bias[oc]);
        }
    }
}

void upsample_nearest_fc(const float *in_fc, int channels, int in_f, int out_f, float *out_fc) {
    const size_t row_bytes = static_cast<size_t>(channels) * sizeof(float);
    for (int f = 0; f < out_f; ++f) {
        const int src_f = (f * in_f) / out_f;
        std::memcpy(out_fc + f * channels, in_fc + src_f * channels, row_bytes);
    }
}

}  // namespace

void EkagrahaEngine::init() {
    if (!initialized_) {
        unpack_int8_weights(kW_enc1_conv_conv_weight, kW_enc1_conv_conv_weight_scale, w_enc1_, 480);
        unpack_int8_weights(kW_enc2_dw_conv_weight, kW_enc2_dw_conv_weight_scale, w_enc2_dw_, 240);
        unpack_int8_weights(kW_enc2_pw_weight, kW_enc2_pw_weight_scale, w_enc2_pw_, 768);
        unpack_int8_weights(kW_enc3_dw_conv_weight, kW_enc3_dw_conv_weight_scale, w_enc3_dw_, 320);
        unpack_int8_weights(kW_enc3_pw_weight, kW_enc3_pw_weight_scale, w_enc3_pw_, 1280);
        unpack_int8_weights(kW_gru_weight_ih_l0, kW_gru_weight_ih_l0_scale, w_gru_ih_, 18720);
        unpack_int8_weights(kW_gru_weight_hh_l0, kW_gru_weight_hh_l0_scale, w_gru_hh_, 8112);
        unpack_int8_weights(kW_bottleneck_proj_weight, kW_bottleneck_proj_weight_scale, w_bn_proj_, 6240);
        unpack_int8_weights(kW_dec3_dw_conv_weight, kW_dec3_dw_conv_weight_scale, w_dec3_dw_, 200);
        unpack_int8_weights(kW_dec3_pw_weight, kW_dec3_pw_weight_scale, w_dec3_pw_, 1280);
        unpack_int8_weights(kW_dec2_dw_conv_weight, kW_dec2_dw_conv_weight_scale, w_dec2_dw_, 160);
        unpack_int8_weights(kW_dec2_pw_weight, kW_dec2_pw_weight_scale, w_dec2_pw_, 768);
        unpack_int8_weights(kW_dec1_dw_conv_weight, kW_dec1_dw_conv_weight_scale, w_dec1_dw_, 120);
        unpack_int8_weights(kW_dec1_pw_weight, kW_dec1_pw_weight_scale, w_dec1_pw_, 576);
        initialized_ = true;
    }
    reset_state();
}

void EkagrahaEngine::reset_state() {
    std::memset(enc1_cache_, 0, sizeof(enc1_cache_));
    std::memset(enc2_cache_, 0, sizeof(enc2_cache_));
    std::memset(enc3_cache_, 0, sizeof(enc3_cache_));
    std::memset(gru_h_, 0, sizeof(gru_h_));
}

void EkagrahaEngine::process_frame(const float *in_re, const float *in_im, float *out_re, float *out_im) {
    float curr_in[2 * kF0];
    std::memcpy(curr_in, in_re, sizeof(float) * kF0);
    std::memcpy(curr_in + kF0, in_im, sizeof(float) * kF0);

    // 1. Encoder (channel-last [F, C] outputs)
    causal_conv2d_enc1_fc(enc1_cache_, curr_in, w_enc1_, kB_enc1_conv_conv_bias, buf_e1_);
    std::memcpy(enc1_cache_, curr_in, sizeof(curr_in));

    causal_dw_conv2d_t2_k5_s4_fc(
        enc2_cache_, buf_e1_, kC1, kF1, kF2, w_enc2_dw_, kB_enc2_dw_conv_bias, buf_dw_
    );
    pw_conv2d_1x1_fc_simd(buf_dw_, kC1, kC2, kF2, w_enc2_pw_, kB_enc2_pw_bias, buf_e2_);
    std::memcpy(enc2_cache_, buf_e1_, sizeof(enc2_cache_));

    causal_dw_conv2d_t2_k5_s4_fc(
        enc3_cache_, buf_e2_, kC2, kF2, kF3, w_enc3_dw_, kB_enc3_dw_conv_bias, buf_dw_
    );
    pw_conv2d_1x1_fc_simd(buf_dw_, kC2, kC3, kF3, w_enc3_pw_, kB_enc3_pw_bias, buf_e3_);
    std::memcpy(enc3_cache_, buf_e2_, sizeof(enc3_cache_));

    // Transpose [F=3, C=40] -> [C=40, F=3] for GRU input
    for (int f = 0; f < kF3; ++f) {
        for (int c = 0; c < kC3; ++c) {
            buf_gru_in_[c * kF3 + f] = buf_e3_[f * kC3 + c];
        }
    }

    // 2. Unidirectional GRU(120 -> 52) with dsps_dotprod_f32 SIMD
    float gates_i[3 * kGruH];
    float gates_h[3 * kGruH];
    for (int g = 0; g < 3 * kGruH; ++g) {
        float acc_i = 0.0f;
        float acc_h = 0.0f;
        dsps_dotprod_f32(buf_gru_in_, w_gru_ih_ + g * kGruIn, &acc_i, kGruIn);
        dsps_dotprod_f32(gru_h_, w_gru_hh_ + g * kGruH, &acc_h, kGruH);
        gates_i[g] = acc_i + kB_gru_bias_ih_l0[g];
        gates_h[g] = acc_h + kB_gru_bias_hh_l0[g];
    }

    float next_h[kGruH];
    for (int j = 0; j < kGruH; ++j) {
        const float r = sigmoidf(gates_i[j] + gates_h[j]);
        const float z = sigmoidf(gates_i[kGruH + j] + gates_h[kGruH + j]);
        const float n = tanhf(gates_i[2 * kGruH + j] + r * gates_h[2 * kGruH + j]);
        next_h[j] = (1.0f - z) * n + z * gru_h_[j];
    }
    std::memcpy(gru_h_, next_h, sizeof(next_h));

    // Bottleneck Linear(52 -> 120) + ReLU6, transposed directly back to [F=3, C=40]
    for (int c = 0; c < kC3; ++c) {
        for (int f = 0; f < kF3; ++f) {
            const int i = c * kF3 + f;
            float acc = 0.0f;
            dsps_dotprod_f32(gru_h_, w_bn_proj_ + i * kGruH, &acc, kGruH);
            buf_bn_[f * kC3 + c] = relu6(acc + kB_bottleneck_proj_bias[i]);
        }
    }

    // 3. Decoder (channel-last [F, C] + SIMD pointwise convs)
    upsample_nearest_fc(buf_bn_, kC3, kF3, kF2, buf_up1_);
    dw_conv2d_t1_k5_s1_fc(buf_up1_, kC3, kF2, w_dec3_dw_, kB_dec3_dw_conv_bias, buf_dw_);
    pw_conv2d_1x1_fc_simd(buf_dw_, kC3, kC2, kF2, w_dec3_pw_, kB_dec3_pw_bias, buf_d3_);
    for (int i = 0; i < kF2 * kC2; ++i) buf_d3_[i] += buf_e2_[i];

    upsample_nearest_fc(buf_d3_, kC2, kF2, kF1, buf_up2_);
    dw_conv2d_t1_k5_s1_fc(buf_up2_, kC2, kF1, w_dec2_dw_, kB_dec2_dw_conv_bias, buf_dw_);
    pw_conv2d_1x1_fc_simd(buf_dw_, kC2, kC1, kF1, w_dec2_pw_, kB_dec2_pw_bias, buf_d2_);
    for (int i = 0; i < kF1 * kC1; ++i) buf_d2_[i] += buf_e1_[i];

    upsample_nearest_fc(buf_d2_, kC1, kF1, kF0, buf_up3_);
    dw_conv2d_t1_k5_s1_fc(buf_up3_, kC1, kF0, w_dec1_dw_, kB_dec1_dw_conv_bias, buf_dw_);
    pw_conv2d_1x1_fc_simd(buf_dw_, kC1, kC1, kF0, w_dec1_pw_, kB_dec1_pw_bias, buf_d1_);

    // 4. FP32 mask_head(24 -> 2) via dsps_dotprod_f32 + soft silence gate + bounded CRM
    for (int f = 0; f < kF0; ++f) {
        const float *feat = buf_d1_ + f * kC1;
        float raw_r = 0.0f;
        float raw_i = 0.0f;
        dsps_dotprod_f32(feat, kMaskHeadWeight, &raw_r, kC1);
        dsps_dotprod_f32(feat, kMaskHeadWeight + kC1, &raw_i, kC1);
        raw_r += kMaskHeadBias[0];
        raw_i += kMaskHeadBias[1];

        float mr = kEkagrahaMaskBound * tanhf(raw_r);
        float mi = kEkagrahaMaskBound * tanhf(raw_i);
        const float mag_m = sqrtf(mr * mr + mi * mi);
        if (mag_m < 0.04f) {
            mr = 0.0f;
            mi = 0.0f;
        }
        const float xr = in_re[f];
        const float xi = in_im[f];
        out_re[f] = mr * xr - mi * xi;
        out_im[f] = mr * xi + mi * xr;
    }
}
