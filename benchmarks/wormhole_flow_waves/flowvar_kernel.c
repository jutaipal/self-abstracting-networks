/*
 * Scale-Invariant Flow-Variance Wave & Phase-Controlled Flow-Rate C99 Kernel.
 *
 * Extends wormhole_kernel.c with exact analytical gradients for:
 *   1. Scale-invariant centered output-flow variance (deterministic waved dropout):
 *      - Regression (SeqTrap, scalar output):
 *          R_flowvar = (beta_flow / (2 * N)) * sum_{i,k} W2[k]^2 * (h[i,k] - hbar[k])^2
 *      - Classification (ModAdd, p logits):
 *          w2_sq[k] = (1 / p) * sum_c W2[c,k]^2
 *          R_flowvar = (beta_flow / (2 * N)) * sum_{i,k} w2_sq[k] * (h[i,k] - hbar[k])^2
 *   2. Original unsupervised activation-variance penalty (for direct apples-to-apples ablation):
 *          R_actvar = (beta_actvar / (2 * N * H)) * sum_{i,k} (h[i,k] - hbar[k])^2
 *
 * Mathematical invariance property of R_flowvar:
 *   - Strictly invariant to positive layer rescaling (W1[k,:] -> alpha*W1[k,:], W2[:,k] -> W2[:,k]/alpha).
 *   - Strictly invariant to input feature scaling (x_j -> sigma_j * x_j for fixed target y).
 *   - Directly penalizes anti-correlated memorizing cancellations sum_k Var(f_k) - Var(sum_k f_k).
 *
 * Compile: gcc -O3 -march=native -shared -fPIC flowvar_kernel.c -lm -o libflowvar.so
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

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

/* ============================================================================
 * TESTBED 1: Modular Addition (a + b) mod p with exact R_flowvar + R_actvar
 * ============================================================================ */

double modadd_flowvar_fb(
    int N, int p, int D, int H,
    const int32_t *a_idx,
    const int32_t *b_idx,
    const int32_t *y_idx,
    const double *E,          /* [p x D] */
    const double *W1,         /* [H x 2D] */
    const double *b1,         /* [H] */
    const double *W2,         /* [p x H] */
    const double *b2,         /* [p] */
    double p_drop,
    uint64_t rng_seed,
    double beta_actvar,
    double beta_flowvar,
    int compute_grad,
    double *acc_out,
    double *gE,
    double *gW1,
    double *gb1,
    double *gW2,
    double *gb2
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
    double *h_pre = (double *)malloc(sizeof(double) * (size_t)N * H);
    double *dmask = (double *)malloc(sizeof(double) * (size_t)N * H);
    double *probs = (double *)malloc(sizeof(double) * (size_t)N * p);

    uint64_t rng = rng_seed ? rng_seed : 123456789ULL;
    const double drop_scale = (p_drop > 0.0 && p_drop < 1.0) ? (1.0 / (1.0 - p_drop)) : 1.0;

    for (int i = 0; i < N * H; ++i) {
        dmask[i] = (p_drop > 0.0) ? ((rand_u01(&rng) >= p_drop) ? drop_scale : 0.0) : 1.0;
    }

    double total_ce = 0.0;
    int total_correct = 0;

    for (int i = 0; i < N; ++i) {
        const double *ea = E + (size_t)a_idx[i] * D;
        const double *eb = E + (size_t)b_idx[i] * D;
        double *hi = h + (size_t)i * H;
        double *hpi = h_pre + (size_t)i * H;
        const double *mi = dmask + (size_t)i * H;

        for (int k = 0; k < H; ++k) {
            const double *w1k = W1 + (size_t)k * D2;
            double acc = b1[k];
            for (int d = 0; d < D; ++d) acc += w1k[d] * ea[d] + w1k[D + d] * eb[d];
            hpi[k] = acc;
            hi[k] = (acc > 0.0 ? acc : 0.0) * mi[k];
        }

        double *pi = probs + (size_t)i * p;
        double max_l = -1e30;
        int best_c = 0;
        for (int c = 0; c < p; ++c) {
            const double *w2c = W2 + (size_t)c * H;
            double l = b2[c];
            for (int k = 0; k < H; ++k) l += w2c[k] * hi[k];
            pi[c] = l;
            if (l > max_l) { max_l = l; best_c = c; }
        }
        if (best_c == y_idx[i]) total_correct += 1;
        double sum_e = 0.0;
        for (int c = 0; c < p; ++c) {
            pi[c] = exp(pi[c] - max_l);
            sum_e += pi[c];
        }
        double inv_s = 1.0 / sum_e;
        for (int c = 0; c < p; ++c) pi[c] *= inv_s;
        double py = pi[y_idx[i]];
        total_ce -= log(py > 1e-15 ? py : 1e-15);
    }

    *acc_out = (double)total_correct / (double)N;
    double ce_loss = total_ce / (double)N;
    double aux_loss = 0.0;

    double *hbar = NULL;
    double *var_h = NULL;
    double *w2_msq = NULL;
    const double inv_N = 1.0 / (double)N;
    const double inv_p = 1.0 / (double)p;

    if (beta_actvar > 0.0 || beta_flowvar > 0.0) {
        hbar = (double *)calloc((size_t)H, sizeof(double));
        var_h = (double *)calloc((size_t)H, sizeof(double));
        for (int i = 0; i < N; ++i) {
            const double *hi = h + (size_t)i * H;
            for (int k = 0; k < H; ++k) hbar[k] += hi[k];
        }
        for (int k = 0; k < H; ++k) hbar[k] *= inv_N;
        for (int i = 0; i < N; ++i) {
            const double *hi = h + (size_t)i * H;
            for (int k = 0; k < H; ++k) {
                double diff = hi[k] - hbar[k];
                var_h[k] += diff * diff;
            }
        }
        for (int k = 0; k < H; ++k) var_h[k] *= inv_N;

        if (beta_actvar > 0.0) {
            double s = 0.0;
            for (int k = 0; k < H; ++k) s += var_h[k];
            aux_loss += 0.5 * beta_actvar * s / (double)H;
        }
        if (beta_flowvar > 0.0) {
            w2_msq = (double *)calloc((size_t)H, sizeof(double));
            for (int c = 0; c < p; ++c) {
                const double *w2c = W2 + (size_t)c * H;
                for (int k = 0; k < H; ++k) w2_msq[k] += w2c[k] * w2c[k];
            }
            double s = 0.0;
            for (int k = 0; k < H; ++k) {
                w2_msq[k] *= inv_p;
                s += w2_msq[k] * var_h[k];
            }
            aux_loss += 0.5 * beta_flowvar * s;
        }
    }

    if (!compute_grad) {
        free(h); free(h_pre); free(dmask); free(probs);
        if (hbar) free(hbar);
        if (var_h) free(var_h);
        if (w2_msq) free(w2_msq);
        return ce_loss + aux_loss;
    }

    double *dh = (double *)calloc((size_t)N * H, sizeof(double));

    /* Backprop CE -> W2, b2, dh */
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
            for (int k = 0; k < H; ++k) {
                gw2c[k] += dl * hi[k];
                dhi[k] += dl * w2c[k];
            }
        }
    }

    /* Exact aux gradients into dh and gW2 */
    if (beta_actvar > 0.0) {
        double sc = beta_actvar * inv_N / (double)H;
        for (int i = 0; i < N; ++i) {
            const double *hi = h + (size_t)i * H;
            double *dhi = dh + (size_t)i * H;
            for (int k = 0; k < H; ++k) dhi[k] += sc * (hi[k] - hbar[k]);
        }
    }
    if (beta_flowvar > 0.0) {
        double sc_h = beta_flowvar * inv_N;
        for (int i = 0; i < N; ++i) {
            const double *hi = h + (size_t)i * H;
            double *dhi = dh + (size_t)i * H;
            for (int k = 0; k < H; ++k) dhi[k] += sc_h * w2_msq[k] * (hi[k] - hbar[k]);
        }
        double sc_w = beta_flowvar * inv_p;
        for (int c = 0; c < p; ++c) {
            const double *w2c = W2 + (size_t)c * H;
            double *gw2c = gW2 + (size_t)c * H;
            for (int k = 0; k < H; ++k) gw2c[k] += sc_w * w2c[k] * var_h[k];
        }
    }

    /* Backprop dh -> W1, b1, E */
    for (int i = 0; i < N; ++i) {
        const double *ea = E + (size_t)a_idx[i] * D;
        const double *eb = E + (size_t)b_idx[i] * D;
        double *gea = gE + (size_t)a_idx[i] * D;
        double *geb = gE + (size_t)b_idx[i] * D;
        const double *hpi = h_pre + (size_t)i * H;
        const double *mi = dmask + (size_t)i * H;
        const double *dhi = dh + (size_t)i * H;

        for (int k = 0; k < H; ++k) {
            if (hpi[k] <= 0.0 || mi[k] == 0.0) continue;
            double dz = dhi[k] * mi[k];
            gb1[k] += dz;
            double *gw1k = gW1 + (size_t)k * D2;
            const double *w1k = W1 + (size_t)k * D2;
            for (int d = 0; d < D; ++d) {
                gw1k[d] += dz * ea[d];
                gw1k[D + d] += dz * eb[d];
                gea[d] += dz * w1k[d];
                geb[d] += dz * w1k[D + d];
            }
        }
    }

    free(h); free(h_pre); free(dmask); free(probs); free(dh);
    if (hbar) free(hbar);
    if (var_h) free(var_h);
    if (w2_msq) free(w2_msq);
    return ce_loss + aux_loss;
}


/* ============================================================================
 * TESTBED 2: SeqTrap Regression with exact R_flowvar + R_actvar
 * ============================================================================ */

double seqtrap_flowvar_fb(
    int N, int Din, int H,
    const double *X,
    const double *y_true,
    const double *W1,
    const double *b1,
    const double *W2,
    double b2,
    double p_drop,
    uint64_t rng_seed,
    double beta_actvar,
    double beta_flowvar,
    int compute_grad,
    double *mse_out,
    double *gW1,
    double *gb1,
    double *gW2,
    double *gb2
) {
    if (compute_grad) {
        memset(gW1, 0, sizeof(double) * (size_t)H * Din);
        memset(gb1, 0, sizeof(double) * (size_t)H);
        memset(gW2, 0, sizeof(double) * (size_t)H);
        *gb2 = 0.0;
    }

    double *h = (double *)malloc(sizeof(double) * (size_t)N * H);
    double *h_pre = (double *)malloc(sizeof(double) * (size_t)N * H);
    double *dmask = (double *)malloc(sizeof(double) * (size_t)N * H);
    double *y_hat = (double *)malloc(sizeof(double) * (size_t)N);

    uint64_t rng = rng_seed ? rng_seed : 987654321ULL;
    const double drop_scale = (p_drop > 0.0 && p_drop < 1.0) ? (1.0 / (1.0 - p_drop)) : 1.0;
    for (int i = 0; i < N * H; ++i) {
        dmask[i] = (p_drop > 0.0) ? ((rand_u01(&rng) >= p_drop) ? drop_scale : 0.0) : 1.0;
    }

    double sq_err = 0.0;
    for (int i = 0; i < N; ++i) {
        const double *xi = X + (size_t)i * Din;
        double *hi = h + (size_t)i * H;
        double *hpi = h_pre + (size_t)i * H;
        const double *mi = dmask + (size_t)i * H;
        double yp = b2;
        for (int k = 0; k < H; ++k) {
            const double *w1k = W1 + (size_t)k * Din;
            double acc = b1[k];
            for (int d = 0; d < Din; ++d) acc += w1k[d] * xi[d];
            hpi[k] = acc;
            double hk = (acc > 0.0 ? acc : 0.0) * mi[k];
            hi[k] = hk;
            yp += W2[k] * hk;
        }
        y_hat[i] = yp;
        double err = yp - y_true[i];
        sq_err += err * err;
    }

    double mse = sq_err / (double)N;
    *mse_out = mse;
    double half_mse = 0.5 * mse;
    double aux_loss = 0.0;

    double *hbar = NULL;
    double *var_h = NULL;
    const double inv_N = 1.0 / (double)N;

    if (beta_actvar > 0.0 || beta_flowvar > 0.0) {
        hbar = (double *)calloc((size_t)H, sizeof(double));
        var_h = (double *)calloc((size_t)H, sizeof(double));
        for (int i = 0; i < N; ++i) {
            const double *hi = h + (size_t)i * H;
            for (int k = 0; k < H; ++k) hbar[k] += hi[k];
        }
        for (int k = 0; k < H; ++k) hbar[k] *= inv_N;
        for (int i = 0; i < N; ++i) {
            const double *hi = h + (size_t)i * H;
            for (int k = 0; k < H; ++k) {
                double diff = hi[k] - hbar[k];
                var_h[k] += diff * diff;
            }
        }
        for (int k = 0; k < H; ++k) var_h[k] *= inv_N;

        if (beta_actvar > 0.0) {
            double s = 0.0;
            for (int k = 0; k < H; ++k) s += var_h[k];
            aux_loss += 0.5 * beta_actvar * s / (double)H;
        }
        if (beta_flowvar > 0.0) {
            double s = 0.0;
            for (int k = 0; k < H; ++k) s += W2[k] * W2[k] * var_h[k];
            aux_loss += 0.5 * beta_flowvar * s;
        }
    }

    if (!compute_grad) {
        free(h); free(h_pre); free(dmask); free(y_hat);
        if (hbar) free(hbar);
        if (var_h) free(var_h);
        return half_mse + aux_loss;
    }

    double *dh = (double *)calloc((size_t)N * H, sizeof(double));
    for (int i = 0; i < N; ++i) {
        double dy = (y_hat[i] - y_true[i]) * inv_N;
        *gb2 += dy;
        const double *hi = h + (size_t)i * H;
        double *dhi = dh + (size_t)i * H;
        for (int k = 0; k < H; ++k) {
            gW2[k] += dy * hi[k];
            dhi[k] += dy * W2[k];
        }
    }

    if (beta_actvar > 0.0) {
        double sc = beta_actvar * inv_N / (double)H;
        for (int i = 0; i < N; ++i) {
            const double *hi = h + (size_t)i * H;
            double *dhi = dh + (size_t)i * H;
            for (int k = 0; k < H; ++k) dhi[k] += sc * (hi[k] - hbar[k]);
        }
    }
    if (beta_flowvar > 0.0) {
        double sc_h = beta_flowvar * inv_N;
        for (int i = 0; i < N; ++i) {
            const double *hi = h + (size_t)i * H;
            double *dhi = dh + (size_t)i * H;
            for (int k = 0; k < H; ++k) dhi[k] += sc_h * W2[k] * W2[k] * (hi[k] - hbar[k]);
        }
        for (int k = 0; k < H; ++k) gW2[k] += beta_flowvar * W2[k] * var_h[k];
    }

    for (int i = 0; i < N; ++i) {
        const double *xi = X + (size_t)i * Din;
        const double *hpi = h_pre + (size_t)i * H;
        const double *mi = dmask + (size_t)i * H;
        const double *dhi = dh + (size_t)i * H;
        for (int k = 0; k < H; ++k) {
            if (hpi[k] <= 0.0 || mi[k] == 0.0) continue;
            double dz = dhi[k] * mi[k];
            gb1[k] += dz;
            double *gw1k = gW1 + (size_t)k * Din;
            for (int d = 0; d < Din; ++d) gw1k[d] += dz * xi[d];
        }
    }

    free(h); free(h_pre); free(dmask); free(y_hat); free(dh);
    if (hbar) free(hbar);
    if (var_h) free(var_h);
    return half_mse + aux_loss;
}


void adamw_step(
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
