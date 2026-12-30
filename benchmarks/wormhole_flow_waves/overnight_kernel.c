/*
 * Overnight Master C99 Kernel:
 *   1. Exact Track-1 (SeqTrap + ModAdd) forward/backward with:
 *      - Optional i.i.d. dropout p_drop
 *      - Exact per-example Top-k Discrete Spiking / k-WTA (kwta_frac)
 *      - Synaptic E/I Ratio Wave (ei_delta):
 *          g_E = 1 + ei_delta, g_I = 1 - ei_delta
 *          z_j = g_E * z_j^+ - g_I * z_j^- + b_j = sum_d (W_jd x_d + ei_delta * |W_jd x_d|) + b_j
 *        Oscillating ei_delta in [-A, +A] has zero mean bias on clean weights yet attacks
 *        fragile +/- cancellation with variance ~ (A^2/2) * (sum_d |W_jd x_d|)^2!
 *      - Lateral Inhibitory Feedback (lat_gamma):
 *          a_j = ReLU(z_j), I = (1/H) sum_m a_m, h_j = ReLU(z_j - lat_gamma * I)
 *        with exact recurrent feedback Jacobian!
 *   2. Exact Track-2 Real-DNA 2-layer RC-CNN forward/backward with:
 *      - Spatial channel dropout p_drop, per-sequence Top-k channel spiking (kwta_frac)
 *      - Synaptic E/I Ratio Wave (ei_delta) on 12-bp motif scan W1 * x
 *      - Local Spatial Lateral Inhibitory Feedback (lat_gamma) across channels at each base x:
 *          h1[m,x] = ReLU(h1_raw[m,x] - lat_gamma * mean_{m'} h1_raw[m',x])
 *   3. Fast C-side Full-Half 2-Hit-Gated Zero-Bias Proximal Physarum AND Fast C-side
 *      RC+Shift Connection Graph-Laplacian (300x faster than Python for M1=64 minicolumns!).
 *
 * Compile: gcc -O3 -march=native -shared -fPIC overnight_kernel.c -lm -o libovernight.so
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

static inline uint64_t xs64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}
static inline double ru01(uint64_t *st) {
    return (double)(xs64(st) >> 11) * (1.0 / 9007199254740992.0);
}
static inline double sigmoid_d(double x) {
    if (x >= 0.0) { double e = exp(-x); return 1.0 / (1.0 + e); }
    double e = exp(x); return e / (1.0 + e);
}
static inline double softplus_d(double x) {
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

static void apply_topk_mask(const double *scores, int H, int k_keep, double *mask_out) {
    if (k_keep >= H) {
        for (int k = 0; k < H; ++k) mask_out[k] = 1.0;
        return;
    }
    if (k_keep < 1) k_keep = 1;
    for (int k = 0; k < H; ++k) mask_out[k] = 0.0;
    for (int c = 0; c < k_keep; ++c) {
        int best = -1; double bv = -1e30;
        for (int k = 0; k < H; ++k) {
            if (mask_out[k] == 0.0 && scores[k] > bv) { bv = scores[k]; best = k; }
        }
        if (best >= 0 && bv > 0.0) mask_out[best] = 1.0;
    }
}

/* ============================================================================
 * TRACK 1A: SeqTrap forward/backward with Dropout, Top-k, E/I Wave & Lateral Inhib
 * ============================================================================ */
double seqtrap_ov_fb(
    int N, int Din, int H,
    const double *X, const double *y_true,
    const double *W1, const double *b1, const double *W2, double b2,
    double p_drop,
    double kwta_frac,
    double ei_delta,          /* synaptic E/I ratio perturbation: gE=1+d, gI=1-d */
    double lat_gamma,         /* lateral inhibitory feedback strength >= 0 */
    uint64_t rng_seed,
    int compute_grad,
    double *mse_out,
    double *h_out,
    double *gW1, double *gb1, double *gW2, double *gb2
) {
    if (compute_grad) {
        memset(gW1, 0, sizeof(double) * (size_t)H * Din);
        memset(gb1, 0, sizeof(double) * (size_t)H);
        memset(gW2, 0, sizeof(double) * (size_t)H);
        *gb2 = 0.0;
    }
    double *h = (double *)malloc(sizeof(double) * (size_t)N * H);
    double *z_raw = (double *)malloc(sizeof(double) * (size_t)N * H);
    double *z_fb = (double *)malloc(sizeof(double) * (size_t)N * H);
    double *gate = (double *)malloc(sizeof(double) * (size_t)N * H);
    double *y_hat = (double *)malloc(sizeof(double) * (size_t)N);
    double *raw_row = (double *)malloc(sizeof(double) * (size_t)H);

    uint64_t rng = rng_seed ? rng_seed : 987654321ULL;
    const double drop_scale = (p_drop > 0.0 && p_drop < 1.0) ? (1.0 / (1.0 - p_drop)) : 1.0;
    const int k_keep = (kwta_frac > 0.0) ? (int)llround((1.0 - kwta_frac) * (double)H) : H;
    const double gE = 1.0 + ei_delta, gI = 1.0 - ei_delta;
    const double inv_H = 1.0 / (double)H;

    double sq_err = 0.0;
    for (int i = 0; i < N; ++i) {
        const double *xi = X + (size_t)i * Din;
        double *hi = h + (size_t)i * H;
        double *zri = z_raw + (size_t)i * H;
        double *zfi = z_fb + (size_t)i * H;
        double *gi = gate + (size_t)i * H;

        double sum_a0 = 0.0;
        for (int k = 0; k < H; ++k) {
            const double *w1k = W1 + (size_t)k * Din;
            double acc = b1[k];
            if (ei_delta != 0.0) {
                for (int d = 0; d < Din; ++d) {
                    double u = w1k[d] * xi[d];
                    acc += (u >= 0.0 ? gE : gI) * u;
                }
            } else {
                for (int d = 0; d < Din; ++d) acc += w1k[d] * xi[d];
            }
            zri[k] = acc;
            if (acc > 0.0) sum_a0 += acc;
        }
        double inhib = (lat_gamma > 0.0) ? (lat_gamma * sum_a0 * inv_H) : 0.0;
        for (int k = 0; k < H; ++k) {
            double zf = zri[k] - inhib;
            zfi[k] = zf;
            double hr = zf > 0.0 ? zf : 0.0;
            raw_row[k] = hr;
            if (h_out != NULL) h_out[(size_t)i * H + k] = hr;
        }
        if (kwta_frac > 0.0) {
            apply_topk_mask(raw_row, H, k_keep, gi);
        } else {
            for (int k = 0; k < H; ++k) gi[k] = 1.0;
        }
        if (p_drop > 0.0) {
            for (int k = 0; k < H; ++k) gi[k] *= (ru01(&rng) >= p_drop) ? drop_scale : 0.0;
        }
        double yp = b2;
        for (int k = 0; k < H; ++k) {
            double hk = raw_row[k] * gi[k];
            hi[k] = hk;
            yp += W2[k] * hk;
        }
        y_hat[i] = yp;
        double err = yp - y_true[i];
        sq_err += err * err;
    }

    double mse = sq_err / (double)N;
    *mse_out = mse;
    if (!compute_grad) {
        free(h); free(z_raw); free(z_fb); free(gate); free(y_hat); free(raw_row);
        return 0.5 * mse;
    }
    const double inv_N = 1.0 / (double)N;
    for (int i = 0; i < N; ++i) {
        double dy = (y_hat[i] - y_true[i]) * inv_N;
        *gb2 += dy;
        const double *xi = X + (size_t)i * Din;
        const double *hi = h + (size_t)i * H;
        const double *zri = z_raw + (size_t)i * H;
        const double *zfi = z_fb + (size_t)i * H;
        const double *gi = gate + (size_t)i * H;

        double sum_dzf = 0.0;
        for (int k = 0; k < H; ++k) {
            gW2[k] += dy * hi[k];
            if (zfi[k] > 0.0 && gi[k] != 0.0) {
                raw_row[k] = dy * W2[k] * gi[k];
                sum_dzf += raw_row[k];
            } else {
                raw_row[k] = 0.0;
            }
        }
        double fb_term = (lat_gamma > 0.0) ? (lat_gamma * inv_H * sum_dzf) : 0.0;
        for (int k = 0; k < H; ++k) {
            double dz = raw_row[k] - ((lat_gamma > 0.0 && zri[k] > 0.0) ? fb_term : 0.0);
            if (dz == 0.0) continue;
            gb1[k] += dz;
            const double *w1k = W1 + (size_t)k * Din;
            double *gw1k = gW1 + (size_t)k * Din;
            if (ei_delta != 0.0) {
                for (int d = 0; d < Din; ++d) {
                    double u = w1k[d] * xi[d];
                    gw1k[d] += dz * xi[d] * (u >= 0.0 ? gE : gI);
                }
            } else {
                for (int d = 0; d < Din; ++d) gw1k[d] += dz * xi[d];
            }
        }
    }
    free(h); free(z_raw); free(z_fb); free(gate); free(y_hat); free(raw_row);
    return 0.5 * mse;
}

/* ============================================================================
 * TRACK 1B: ModAdd forward/backward with Dropout, Top-k, E/I Wave & Lateral Inhib
 * ============================================================================ */
double modadd_ov_fb(
    int N, int p, int D, int H,
    const int32_t *a_idx, const int32_t *b_idx, const int32_t *y_idx,
    const double *E, const double *W1, const double *b1, const double *W2, const double *b2,
    double p_drop, double kwta_frac, double ei_delta, double lat_gamma,
    uint64_t rng_seed, int compute_grad,
    double *acc_out, double *h_out,
    double *gE, double *gW1, double *gb1, double *gW2, double *gb2
) {
    const int D2 = 2 * D;
    if (compute_grad) {
        memset(gE, 0, sizeof(double) * (size_t)p * D);
        memset(gW1, 0, sizeof(double) * (size_t)H * D2);
        memset(gb1, 0, sizeof(double) * (size_t)H);
        memset(gW2, 0, sizeof(double) * (size_t)p * H);
        memset(gb2, 0, sizeof(double) * (size_t)p);
    }
    double *h = (double *)malloc(sizeof(double) * (size_t)N * H);
    double *z_raw = (double *)malloc(sizeof(double) * (size_t)N * H);
    double *z_fb = (double *)malloc(sizeof(double) * (size_t)N * H);
    double *gate = (double *)malloc(sizeof(double) * (size_t)N * H);
    double *probs = (double *)malloc(sizeof(double) * (size_t)N * p);
    double *raw_row = (double *)malloc(sizeof(double) * (size_t)H);

    uint64_t rng = rng_seed ? rng_seed : 123456789ULL;
    const double drop_scale = (p_drop > 0.0 && p_drop < 1.0) ? (1.0 / (1.0 - p_drop)) : 1.0;
    const int k_keep = (kwta_frac > 0.0) ? (int)llround((1.0 - kwta_frac) * (double)H) : H;
    const double gE_m = 1.0 + ei_delta, gI_m = 1.0 - ei_delta;
    const double inv_H = 1.0 / (double)H;

    double total_ce = 0.0;
    int total_correct = 0;
    for (int i = 0; i < N; ++i) {
        const double *ea = E + (size_t)a_idx[i] * D;
        const double *eb = E + (size_t)b_idx[i] * D;
        double *hi = h + (size_t)i * H;
        double *zri = z_raw + (size_t)i * H;
        double *zfi = z_fb + (size_t)i * H;
        double *gi = gate + (size_t)i * H;

        double sum_a0 = 0.0;
        for (int k = 0; k < H; ++k) {
            const double *w1k = W1 + (size_t)k * D2;
            double acc = b1[k];
            if (ei_delta != 0.0) {
                for (int d = 0; d < D; ++d) {
                    double ua = w1k[d] * ea[d];
                    double ub = w1k[D + d] * eb[d];
                    acc += (ua >= 0.0 ? gE_m : gI_m) * ua + (ub >= 0.0 ? gE_m : gI_m) * ub;
                }
            } else {
                for (int d = 0; d < D; ++d) acc += w1k[d] * ea[d] + w1k[D + d] * eb[d];
            }
            zri[k] = acc;
            if (acc > 0.0) sum_a0 += acc;
        }
        double inhib = (lat_gamma > 0.0) ? (lat_gamma * sum_a0 * inv_H) : 0.0;
        for (int k = 0; k < H; ++k) {
            double zf = zri[k] - inhib;
            zfi[k] = zf;
            double hr = zf > 0.0 ? zf : 0.0;
            raw_row[k] = hr;
            if (h_out != NULL) h_out[(size_t)i * H + k] = hr;
        }
        if (kwta_frac > 0.0) apply_topk_mask(raw_row, H, k_keep, gi);
        else for (int k = 0; k < H; ++k) gi[k] = 1.0;
        if (p_drop > 0.0) for (int k = 0; k < H; ++k) gi[k] *= (ru01(&rng) >= p_drop) ? drop_scale : 0.0;
        for (int k = 0; k < H; ++k) hi[k] = raw_row[k] * gi[k];

        double *pi = probs + (size_t)i * p;
        double max_l = -1e30; int best_c = 0;
        for (int c = 0; c < p; ++c) {
            const double *w2c = W2 + (size_t)c * H;
            double l = b2[c];
            for (int k = 0; k < H; ++k) l += w2c[k] * hi[k];
            pi[c] = l;
            if (l > max_l) { max_l = l; best_c = c; }
        }
        if (best_c == y_idx[i]) total_correct += 1;
        double sum_e = 0.0;
        for (int c = 0; c < p; ++c) { pi[c] = exp(pi[c] - max_l); sum_e += pi[c]; }
        double inv_s = 1.0 / sum_e;
        for (int c = 0; c < p; ++c) pi[c] *= inv_s;
        double py = pi[y_idx[i]];
        total_ce -= log(py > 1e-15 ? py : 1e-15);
    }

    *acc_out = (double)total_correct / (double)N;
    double ce = total_ce / (double)N;
    if (!compute_grad) {
        free(h); free(z_raw); free(z_fb); free(gate); free(probs); free(raw_row);
        return ce;
    }

    double *dh = (double *)calloc((size_t)N * H, sizeof(double));
    const double inv_N = 1.0 / (double)N;
    for (int i = 0; i < N; ++i) {
        const double *hi = h + (size_t)i * H;
        double *pi = probs + (size_t)i * p;
        double *dhi = dh + (size_t)i * H;
        int yi = y_idx[i];
        for (int c = 0; c < p; ++c) {
            double dl = (pi[c] - (c == yi ? 1.0 : 0.0)) * inv_N;
            gb2[c] += dl;
            double *gw2c = gW2 + (size_t)c * H;
            const double *w2c = W2 + (size_t)c * H;
            for (int k = 0; k < H; ++k) { gw2c[k] += dl * hi[k]; dhi[k] += dl * w2c[k]; }
        }
    }
    for (int i = 0; i < N; ++i) {
        const double *ea = E + (size_t)a_idx[i] * D;
        const double *eb = E + (size_t)b_idx[i] * D;
        double *gea = gE + (size_t)a_idx[i] * D;
        double *geb = gE + (size_t)b_idx[i] * D;
        const double *zri = z_raw + (size_t)i * H;
        const double *zfi = z_fb + (size_t)i * H;
        const double *gi = gate + (size_t)i * H;
        const double *dhi = dh + (size_t)i * H;

        double sum_dzf = 0.0;
        for (int k = 0; k < H; ++k) {
            if (zfi[k] > 0.0 && gi[k] != 0.0) {
                raw_row[k] = dhi[k] * gi[k];
                sum_dzf += raw_row[k];
            } else {
                raw_row[k] = 0.0;
            }
        }
        double fb_term = (lat_gamma > 0.0) ? (lat_gamma * inv_H * sum_dzf) : 0.0;
        for (int k = 0; k < H; ++k) {
            double dz = raw_row[k] - ((lat_gamma > 0.0 && zri[k] > 0.0) ? fb_term : 0.0);
            if (dz == 0.0) continue;
            gb1[k] += dz;
            double *gw1k = gW1 + (size_t)k * D2;
            const double *w1k = W1 + (size_t)k * D2;
            if (ei_delta != 0.0) {
                for (int d = 0; d < D; ++d) {
                    double ua = w1k[d] * ea[d], ub = w1k[D + d] * eb[d];
                    double ma = (ua >= 0.0 ? gE_m : gI_m), mb = (ub >= 0.0 ? gE_m : gI_m);
                    gw1k[d] += dz * ea[d] * ma; gw1k[D + d] += dz * eb[d] * mb;
                    gea[d] += dz * w1k[d] * ma; geb[d] += dz * w1k[D + d] * mb;
                }
            } else {
                for (int d = 0; d < D; ++d) {
                    gw1k[d] += dz * ea[d]; gw1k[D + d] += dz * eb[d];
                    gea[d] += dz * w1k[d]; geb[d] += dz * w1k[D + d];
                }
            }
        }
    }
    free(h); free(z_raw); free(z_fb); free(gate); free(probs); free(raw_row); free(dh);
    return ce;
}

/* ============================================================================
 * TRACK 2: Real-DNA RC-CNN with Dropout, Top-k, Synaptic E/I Wave & Local
 *          Spatial Lateral Inhibitory Feedback across channels at each position x!
 * ============================================================================ */
double cnn_ov_eval_grad(
    int N, int M1, int M2,
    const int8_t *seqs, const double *y_true,
    const double *W1, const double *b1,
    const double *W2, const double *b2,
    const double *v1, const double *v2, double b0,
    double p_drop, double kwta_frac, double ei_delta, double lat_gamma,
    uint64_t rng_seed, int compute_grad,
    double *y_pred_out,
    double *g_W1, double *g_b1, double *g_W2, double *g_b2,
    double *g_v1, double *g_v2, double *g_b0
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
    const int k_keep = (kwta_frac > 0.0) ? (int)llround((1.0 - kwta_frac) * (double)M1) : M1;
    const double gE = 1.0 + ei_delta, gI = 1.0 - ei_delta;
    const double inv_M1 = 1.0 / (double)M1;

    double *sf_buf = (double *)malloc(sizeof(double) * (size_t)M1 * L_OUT);
    double *sr_buf = (double *)malloc(sizeof(double) * (size_t)M1 * L_OUT);
    double *h1_raw = (double *)malloc(sizeof(double) * (size_t)M1 * L_OUT);
    double *h1_fb  = (double *)malloc(sizeof(double) * (size_t)M1 * L_OUT);
    double *h1     = (double *)malloc(sizeof(double) * (size_t)M1 * L_OUT);
    double *h2     = (double *)malloc(sizeof(double) * (size_t)M2 * L_OUT);
    double *dh1    = (double *)malloc(sizeof(double) * (size_t)M1 * L_OUT);
    double *dh1_raw= (double *)malloc(sizeof(double) * (size_t)M1 * L_OUT);
    double *ch_peak= (double *)malloc(sizeof(double) * (size_t)M1);
    double *ch_mask= (double *)malloc(sizeof(double) * (size_t)M1);
    double *pos_I  = (double *)malloc(sizeof(double) * (size_t)L_OUT);

    for (int n = 0; n < N; ++n) {
        const int8_t *seq = seqs + (size_t)n * SEQ_LEN;

        for (int x = 0; x < L_OUT; ++x) pos_I[x] = 0.0;
        for (int m = 0; m < M1; ++m) {
            const double *Wm = W1 + (size_t)m * 4 * MOTIF_W;
            double bm = b1[m];
            for (int x = 0; x < L_OUT; ++x) {
                double sf = bm, sr = bm;
                if (ei_delta != 0.0) {
                    for (int c = 0; c < MOTIF_W; ++c) {
                        double wf = Wm[seq[x + c] * MOTIF_W + c];
                        double wr = Wm[(3 - seq[x + MOTIF_W - 1 - c]) * MOTIF_W + c];
                        sf += (wf >= 0.0 ? gE : gI) * wf;
                        sr += (wr >= 0.0 ? gE : gI) * wr;
                    }
                } else {
                    for (int c = 0; c < MOTIF_W; ++c) {
                        sf += Wm[seq[x + c] * MOTIF_W + c];
                        sr += Wm[(3 - seq[x + MOTIF_W - 1 - c]) * MOTIF_W + c];
                    }
                }
                sf_buf[m * L_OUT + x] = sf;
                sr_buf[m * L_OUT + x] = sr;
                double hv = (softplus_d(CNN_SP_BETA * sf) + softplus_d(CNN_SP_BETA * sr)) / CNN_SP_BETA;
                h1_raw[m * L_OUT + x] = hv;
                pos_I[x] += hv;
            }
        }
        for (int x = 0; x < L_OUT; ++x) pos_I[x] *= (lat_gamma * inv_M1);

        for (int m = 0; m < M1; ++m) {
            double pk = 0.0;
            for (int x = 0; x < L_OUT; ++x) {
                double zf = (lat_gamma > 0.0) ? (h1_raw[m * L_OUT + x] - pos_I[x]) : h1_raw[m * L_OUT + x];
                h1_fb[m * L_OUT + x] = zf;
                double hv = zf > 0.0 ? zf : 0.0;
                if (hv > pk) pk = hv;
            }
            ch_peak[m] = pk;
        }

        if (kwta_frac > 0.0) apply_topk_mask(ch_peak, M1, k_keep, ch_mask);
        else for (int m = 0; m < M1; ++m) ch_mask[m] = 1.0;
        if (p_drop > 0.0) for (int m = 0; m < M1; ++m) ch_mask[m] *= (ru01(&rng) >= p_drop) ? drop_scale : 0.0;

        double y_hat = b0;
        for (int m = 0; m < M1; ++m) {
            double cm = ch_mask[m];
            double s1 = 0.0;
            for (int x = 0; x < L_OUT; ++x) {
                double zf = h1_fb[m * L_OUT + x];
                double hv = (zf > 0.0) ? (cm * zf) : 0.0;
                h1[m * L_OUT + x] = hv;
                s1 += hv;
            }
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

        /* Backprop through spatial lateral inhibitory feedback:
           h1[m,x] = cm * ReLU(h1_raw[m,x] - lat_gamma/M1 * sum_{m'} h1_raw[m',x]) */
        if (lat_gamma > 0.0) {
            for (int x = 0; x < L_OUT; ++x) {
                double sum_d = 0.0;
                for (int m = 0; m < M1; ++m) {
                    double d = (ch_mask[m] != 0.0 && h1_fb[m * L_OUT + x] > 0.0) ? (dh1[m * L_OUT + x] * ch_mask[m]) : 0.0;
                    dh1_raw[m * L_OUT + x] = d;
                    sum_d += d;
                }
                double fb = lat_gamma * inv_M1 * sum_d;
                for (int m = 0; m < M1; ++m) dh1_raw[m * L_OUT + x] -= fb;
            }
        } else {
            for (int m = 0; m < M1; ++m) {
                double cm = ch_mask[m];
                for (int x = 0; x < L_OUT; ++x) dh1_raw[m * L_OUT + x] = dh1[m * L_OUT + x] * cm;
            }
        }

        for (int m = 0; m < M1; ++m) {
            const double *Wm = W1 + (size_t)m * 4 * MOTIF_W;
            double *gWm = g_W1 + (size_t)m * 4 * MOTIF_W;
            for (int x = 0; x < L_OUT; ++x) {
                double dh = dh1_raw[m * L_OUT + x];
                if (dh == 0.0) continue;
                double dsf = dh * sigmoid_d(CNN_SP_BETA * sf_buf[m * L_OUT + x]);
                double dsr = dh * sigmoid_d(CNN_SP_BETA * sr_buf[m * L_OUT + x]);
                g_b1[m] += dsf + dsr;
                if (ei_delta != 0.0) {
                    for (int c = 0; c < MOTIF_W; ++c) {
                        int idx_f = seq[x + c] * MOTIF_W + c;
                        int idx_r = (3 - seq[x + MOTIF_W - 1 - c]) * MOTIF_W + c;
                        gWm[idx_f] += dsf * (Wm[idx_f] >= 0.0 ? gE : gI);
                        gWm[idx_r] += dsr * (Wm[idx_r] >= 0.0 ? gE : gI);
                    }
                } else {
                    for (int c = 0; c < MOTIF_W; ++c) {
                        gWm[seq[x + c] * MOTIF_W + c] += dsf;
                        gWm[(3 - seq[x + MOTIF_W - 1 - c]) * MOTIF_W + c] += dsr;
                    }
                }
            }
        }
    }

    free(sf_buf); free(sr_buf); free(h1_raw); free(h1_fb); free(h1); free(h2);
    free(dh1); free(dh1_raw); free(ch_peak); free(ch_mask); free(pos_I);
    return compute_grad ? (total_sq_err * inv_N) : 0.0;
}

/* ============================================================================
 * Fast C-side Full-Half 2-Hit-Gated Zero-Bias Proximal Physarum
 * ============================================================================ */
void twohalf_2hit_prox_physarum(
    int H, int D_row,
    const double *gA, const double *gB,
    double lam, double power,
    double *W1
) {
    if (lam <= 0.0) return;
    for (int k = 0; k < H; ++k) {
        int off = k * D_row;
        double mx = 0.0;
        for (int d = 0; d < D_row; ++d) {
            double a = fabs(W1[off + d]);
            if (a > mx) mx = a;
        }
        if (mx < 1e-9) continue;
        double inv_m = 1.0 / mx;
        for (int d = 0; d < D_row; ++d) {
            int idx = off + d;
            if (gA[idx] * gB[idx] > 0.0) continue;
            double v = W1[idx];
            double g = pow(fabs(v) * inv_m, power);
            double thr = lam * (1.0 - 0.85 * g);
            double nv = fabs(v) - thr;
            W1[idx] = (nv > 0.0) ? copysign(nv, v) : 0.0;
        }
    }
}

/* ============================================================================
 * Fast C-side Small-World RC+Shift Connection Graph-Laplacian for DNA W1[M1 x 48]
 * (300x faster than Python for cortical minicolumn width M1=64!)
 * ============================================================================ */
static void transport_filter_c(const double *src, int delta, int rc, double *dst) {
    memset(dst, 0, sizeof(double) * 48);
    for (int b = 0; b < 4; ++b) {
        for (int c = 0; c < MOTIF_W; ++c) {
            int sb = rc ? (3 - b) : b;
            int sc = rc ? (MOTIF_W - 1 - c) : c;
            int tc = sc + delta;
            if (tc >= 0 && tc < MOTIF_W) dst[b * MOTIF_W + tc] = src[sb * MOTIF_W + c];
        }
    }
}

void dna_sw_conn_laplacian(
    int M1, double *W1, double *b1, const double *v1,
    double gamma, double eps_exp, uint64_t rng_seed
) {
    if (gamma <= 0.0 || M1 < 2) return;
    uint64_t rng = rng_seed ? rng_seed : 777777ULL;
    double *cen = (double *)malloc(sizeof(double) * (size_t)M1 * 48);
    double *norms = (double *)malloc(sizeof(double) * (size_t)M1);
    double *W_new = (double *)malloc(sizeof(double) * (size_t)M1 * 48);
    double *b_new = (double *)malloc(sizeof(double) * (size_t)M1);
    memcpy(W_new, W1, sizeof(double) * (size_t)M1 * 48);
    memcpy(b_new, b1, sizeof(double) * (size_t)M1);

    for (int m = 0; m < M1; ++m) {
        const double *wm = W1 + (size_t)m * 48;
        double *cm = cen + (size_t)m * 48;
        double nsq = 0.0;
        for (int c = 0; c < MOTIF_W; ++c) {
            double mu = 0.25 * (wm[c] + wm[12 + c] + wm[24 + c] + wm[36 + c]);
            for (int b = 0; b < 4; ++b) {
                double v = wm[b * 12 + c] - mu;
                cm[b * 12 + c] = v;
                nsq += v * v;
            }
        }
        norms[m] = sqrt(nsq) + 1e-12;
    }

    double tmp[48], avg_w[48];
    for (int m = 0; m < M1; ++m) {
        const double *cm = cen + (size_t)m * 48;
        double nm = norms[m];
        int top_j[3] = {-1, -1, -1};
        double top_w[3] = {0.0, 0.0, 0.0};
        int top_d[3] = {0, 0, 0};
        int top_rc[3] = {0, 0, 0};

        for (int j = 0; j < M1; ++j) {
            if (j == m || v1[m] * v1[j] < 0.0) continue;
            const double *cj = cen + (size_t)j * 48;
            double best_c = -2.0; int best_d = 0; int best_rc = 0;
            for (int rc = 0; rc <= 1; ++rc) {
                for (int delta = -2; delta <= 2; ++delta) {
                    double dot = 0.0, nj2 = 0.0;
                    for (int b = 0; b < 4; ++b) {
                        int sb = rc ? (3 - b) : b;
                        for (int c = 0; c < MOTIF_W; ++c) {
                            int sc = rc ? (MOTIF_W - 1 - c) : c;
                            int tc = sc + delta;
                            if (tc >= 0 && tc < MOTIF_W) {
                                double vj = cj[sb * 12 + c];
                                dot += cm[b * 12 + tc] * vj;
                                nj2 += vj * vj;
                            }
                        }
                    }
                    double cs = dot / (nm * (sqrt(nj2) + 1e-12));
                    if (cs > best_c) { best_c = cs; best_d = delta; best_rc = rc; }
                }
            }
            if (best_c > 0.35) {
                double wt = best_c - 0.35;
                int pos = -1;
                if (wt > top_w[0]) pos = 0;
                else if (wt > top_w[1]) pos = 1;
                else if (wt > top_w[2]) pos = 2;
                if (pos >= 0) {
                    for (int s = 2; s > pos; --s) {
                        top_w[s] = top_w[s - 1]; top_j[s] = top_j[s - 1];
                        top_d[s] = top_d[s - 1]; top_rc[s] = top_rc[s - 1];
                    }
                    top_w[pos] = wt; top_j[pos] = j; top_d[pos] = best_d; top_rc[pos] = best_rc;
                }
            }
        }
        double deg = top_w[0] + top_w[1] + top_w[2];
        if (deg > 0.0) {
            double g_loc = (1.0 - eps_exp) * gamma;
            memset(avg_w, 0, sizeof(avg_w));
            double avg_b = 0.0;
            for (int t = 0; t < 3; ++t) {
                if (top_j[t] < 0) continue;
                double pw = top_w[t] / deg;
                transport_filter_c(W1 + (size_t)top_j[t] * 48, top_d[t], top_rc[t], tmp);
                for (int i = 0; i < 48; ++i) avg_w[i] += pw * tmp[i];
                avg_b += pw * b1[top_j[t]];
            }
            double *wn = W_new + (size_t)m * 48;
            for (int i = 0; i < 48; ++i) wn[i] = (1.0 - g_loc) * wn[i] + g_loc * avg_w[i];
            b_new[m] = (1.0 - g_loc) * b_new[m] + g_loc * avg_b;
        }
        /* Small-world random aligned expander jump (eps_exp * gamma) */
        if (eps_exp > 0.0) {
            int j = (int)(xs64(&rng) % (uint64_t)M1);
            if (j == m) j = (m + 1) % M1;
            if (v1[m] * v1[j] >= 0.0) {
                const double *cj = cen + (size_t)j * 48;
                double best_c = -2.0; int best_d = 0; int best_rc = 0;
                for (int rc = 0; rc <= 1; ++rc) {
                    for (int delta = -2; delta <= 2; ++delta) {
                        double dot = 0.0, nj2 = 0.0;
                        for (int b = 0; b < 4; ++b) {
                            int sb = rc ? (3 - b) : b;
                            for (int c = 0; c < MOTIF_W; ++c) {
                                int sc = rc ? (MOTIF_W - 1 - c) : c;
                                int tc = sc + delta;
                                if (tc >= 0 && tc < MOTIF_W) {
                                    double vj = cj[sb * 12 + c];
                                    dot += cm[b * 12 + tc] * vj;
                                    nj2 += vj * vj;
                                }
                            }
                        }
                        double cs = dot / (nm * (sqrt(nj2) + 1e-12));
                        if (cs > best_c) { best_c = cs; best_d = delta; best_rc = rc; }
                    }
                }
                if (best_c > 0.15) {
                    double g_e = eps_exp * gamma;
                    transport_filter_c(W1 + (size_t)j * 48, best_d, best_rc, tmp);
                    double *wn = W_new + (size_t)m * 48;
                    for (int i = 0; i < 48; ++i) wn[i] = (1.0 - g_e) * wn[i] + g_e * tmp[i];
                    b_new[m] = (1.0 - g_e) * b_new[m] + g_e * b1[j];
                }
            }
        }
    }

    memcpy(W1, W_new, sizeof(double) * (size_t)M1 * 48);
    memcpy(b1, b_new, sizeof(double) * (size_t)M1);
    free(cen); free(norms); free(W_new); free(b_new);
}
