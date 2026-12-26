/*
 * Track-2 Real-DNA 2-Layer RC-Equivariant 1D CNN Kernel with Exact Inverted
 * Spatial Channel Dropout and Fast C-side Decoupled AdamW.
 *
 * Architecture matches benchmarks/track2_dcbe_tfin3d/track2_kernel.c verbatim:
 *   Layer 1 (Encoder): M1 RC-equivariant 12-bp motif filters (W1, b1):
 *       h1_raw[m, x] = (softplus(3*(conv_f + b1[m])) + softplus(3*(conv_r + b1[m]))) / 3
 *       h1[m, x]     = h1_raw[m, x] * mask[n, m]     (SpatialDropout1D per seq & motif channel)
 *   Layer 2 (Decoder): M2 9-bp interaction filters (W2, b2) + skip/readout (v1, v2, b0):
 *       h2[j, x]     = tanh(b2[j] + sum_{m, d=-4..4} W2[j, m, d+4] * h1[m, x+d])
 *       y_hat        = b0 + sum_{m, x} v1[m] * h1[m, x] + sum_{j, x} v2[j] * h2[j, x]
 *
 * Compile: gcc -O3 -march=native -shared -fPIC track2_cnn_flowwave.c -lm -o libtrack2_cnn.so
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define SEQ_LEN 60
#define MOTIF_W 12
#define L_OUT   49
#define CNN_K2  9
#define CNN_PAD 4
#define CNN_SP_BETA 3.0

static inline uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static inline double rand_u01(uint64_t *state) {
    return (double)(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0);
}

static inline double sigmoid_d(double x) {
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        double e = exp(x);
        return e / (1.0 + e);
    }
}

static inline double softplus_d(double x) {
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

double cnn_flowwave_eval_grad(
    int N,
    int M1,
    int M2,
    const int8_t *seqs,
    const double *y_true,
    const double *W1,      /* [M1 * 4 * 12] */
    const double *b1,      /* [M1] */
    const double *W2,      /* [M2 * M1 * 9] */
    const double *b2,      /* [M2] */
    const double *v1,      /* [M1] */
    const double *v2,      /* [M2] */
    double b0,
    double p_drop,         /* Spatial channel dropout rate on h1 [0, 1) */
    uint64_t rng_seed,
    int compute_grad,
    double *y_pred_out,
    double *g_W1,
    double *g_b1,
    double *g_W2,
    double *g_b2,
    double *g_v1,
    double *g_v2,
    double *g_b0
) {
    const int n_W1 = M1 * 4 * MOTIF_W;
    const int n_W2 = M2 * M1 * CNN_K2;
    if (compute_grad) {
        memset(g_W1, 0, sizeof(double) * (size_t)n_W1);
        memset(g_b1, 0, sizeof(double) * (size_t)M1);
        memset(g_W2, 0, sizeof(double) * (size_t)n_W2);
        memset(g_b2, 0, sizeof(double) * (size_t)M2);
        memset(g_v1, 0, sizeof(double) * (size_t)M1);
        memset(g_v2, 0, sizeof(double) * (size_t)M2);
        *g_b0 = 0.0;
    }

    const double inv_N = 1.0 / (double)N;
    double total_sq_err = 0.0;

    uint64_t rng = rng_seed ? rng_seed : 123456789ULL;
    const double drop_scale = (p_drop > 0.0 && p_drop < 1.0) ? (1.0 / (1.0 - p_drop)) : 1.0;

    double *sf_buf = (double *)malloc(sizeof(double) * (size_t)M1 * L_OUT);
    double *sr_buf = (double *)malloc(sizeof(double) * (size_t)M1 * L_OUT);
    double *h1 = (double *)malloc(sizeof(double) * (size_t)M1 * L_OUT);
    double *h2 = (double *)malloc(sizeof(double) * (size_t)M2 * L_OUT);
    double *dh1 = (double *)malloc(sizeof(double) * (size_t)M1 * L_OUT);
    double *ch_mask = (double *)malloc(sizeof(double) * (size_t)M1);

    for (int n = 0; n < N; ++n) {
        const int8_t *seq = seqs + (size_t)n * SEQ_LEN;

        for (int m = 0; m < M1; ++m) {
            if (p_drop > 0.0) {
                ch_mask[m] = (rand_u01(&rng) >= p_drop) ? drop_scale : 0.0;
            } else {
                ch_mask[m] = 1.0;
            }
        }

        for (int m = 0; m < M1; ++m) {
            const double *Wm = W1 + (size_t)m * 4 * MOTIF_W;
            double bm = b1[m];
            double cm = ch_mask[m];
            for (int x = 0; x < L_OUT; ++x) {
                double sf = bm, sr = bm;
                for (int c = 0; c < MOTIF_W; ++c) {
                    sf += Wm[seq[x + c] * MOTIF_W + c];
                    sr += Wm[(3 - seq[x + MOTIF_W - 1 - c]) * MOTIF_W + c];
                }
                sf_buf[m * L_OUT + x] = sf;
                sr_buf[m * L_OUT + x] = sr;
                h1[m * L_OUT + x] = cm * (softplus_d(CNN_SP_BETA * sf) + softplus_d(CNN_SP_BETA * sr)) / CNN_SP_BETA;
            }
        }

        double y_hat = b0;
        for (int m = 0; m < M1; ++m) {
            double s1 = 0.0;
            for (int x = 0; x < L_OUT; ++x) s1 += h1[m * L_OUT + x];
            y_hat += v1[m] * s1;
        }

        for (int j = 0; j < M2; ++j) {
            const double *W2j = W2 + (size_t)j * M1 * CNN_K2;
            double bj = b2[j];
            double s2 = 0.0;
            for (int x = 0; x < L_OUT; ++x) {
                double acc = bj;
                for (int m = 0; m < M1; ++m) {
                    if (ch_mask[m] == 0.0) continue;
                    const double *W2jm = W2j + m * CNN_K2;
                    const double *h1m = h1 + m * L_OUT;
                    for (int k = 0; k < CNN_K2; ++k) {
                        int xp = x + k - CNN_PAD;
                        if (xp >= 0 && xp < L_OUT) acc += W2jm[k] * h1m[xp];
                    }
                }
                double hv = tanh(acc);
                h2[j * L_OUT + x] = hv;
                s2 += hv;
            }
            y_hat += v2[j] * s2;
        }
        y_pred_out[n] = y_hat;

        if (!compute_grad) continue;

        double err = y_hat - y_true[n];
        total_sq_err += 0.5 * err * err;
        double dy = err * inv_N;
        *g_b0 += dy;

        memset(dh1, 0, sizeof(double) * (size_t)M1 * L_OUT);
        for (int m = 0; m < M1; ++m) {
            if (ch_mask[m] == 0.0) continue;
            double s1 = 0.0;
            for (int x = 0; x < L_OUT; ++x) {
                s1 += h1[m * L_OUT + x];
                dh1[m * L_OUT + x] = dy * v1[m];
            }
            g_v1[m] += dy * s1;
        }

        for (int j = 0; j < M2; ++j) {
            const double *W2j = W2 + (size_t)j * M1 * CNN_K2;
            double *gW2j = g_W2 + (size_t)j * M1 * CNN_K2;
            double s2 = 0.0;
            for (int x = 0; x < L_OUT; ++x) {
                double hv = h2[j * L_OUT + x];
                s2 += hv;
                double dacc = dy * v2[j] * (1.0 - hv * hv);
                g_b2[j] += dacc;
                for (int m = 0; m < M1; ++m) {
                    if (ch_mask[m] == 0.0) continue;
                    const double *W2jm = W2j + m * CNN_K2;
                    double *gW2jm = gW2j + m * CNN_K2;
                    const double *h1m = h1 + m * L_OUT;
                    double *dh1m = dh1 + m * L_OUT;
                    for (int k = 0; k < CNN_K2; ++k) {
                        int xp = x + k - CNN_PAD;
                        if (xp >= 0 && xp < L_OUT) {
                            gW2jm[k] += dacc * h1m[xp];
                            dh1m[xp] += dacc * W2jm[k];
                        }
                    }
                }
            }
            g_v2[j] += dy * s2;
        }

        for (int m = 0; m < M1; ++m) {
            double cm = ch_mask[m];
            if (cm == 0.0) continue;
            double *gWm = g_W1 + (size_t)m * 4 * MOTIF_W;
            for (int x = 0; x < L_OUT; ++x) {
                double dh = dh1[m * L_OUT + x] * cm;
                double dsf = dh * sigmoid_d(CNN_SP_BETA * sf_buf[m * L_OUT + x]);
                double dsr = dh * sigmoid_d(CNN_SP_BETA * sr_buf[m * L_OUT + x]);
                g_b1[m] += dsf + dsr;
                for (int c = 0; c < MOTIF_W; ++c) {
                    gWm[seq[x + c] * MOTIF_W + c] += dsf;
                    gWm[(3 - seq[x + MOTIF_W - 1 - c]) * MOTIF_W + c] += dsr;
                }
            }
        }
    }

    free(sf_buf); free(sr_buf); free(h1); free(h2); free(dh1); free(ch_mask);
    return compute_grad ? (total_sq_err * inv_N) : 0.0;
}

void adamw_vec_step(
    int n_params,
    double *param,
    const double *grad,
    double *m_buf,
    double *v_buf,
    double lr,
    double wd,
    double b1,
    double b2,
    double eps,
    int step_t
) {
    double bc1 = 1.0 - pow(b1, (double)step_t);
    double bc2 = 1.0 - pow(b2, (double)step_t);
    for (int i = 0; i < n_params; ++i) {
        double g = grad[i];
        double mk = b1 * m_buf[i] + (1.0 - b1) * g;
        double vk = b2 * v_buf[i] + (1.0 - b2) * g * g;
        m_buf[i] = mk;
        v_buf[i] = vk;
        double p = param[i];
        p -= lr * wd * p;
        p -= lr * (mk / bc1) / (sqrt(vk / bc2) + eps);
        param[i] = p;
    }
}
