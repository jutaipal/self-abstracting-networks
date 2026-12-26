/*
 * Track-1 Wormhole & Flow-Rate Wave Kernel (C99 + OpenMP).
 *
 * Implements two fast, exact-gradient memorization-to-abstraction testbeds:
 *   1. Modular Addition Grokking Trap: (a + b) mod p
 *      Architecture (matching grokking_wake_sleep.py):
 *        E [p x D], x = [E[a], E[b]] in R^{2D},
 *        h = ReLU(W1 x + b1) in R^H,
 *        logits = W2 h + b2 in R^p, cross-entropy loss.
 *   2. Fragmented Sequence-Grammar + Correlated Decoy Flanks Trap:
 *      Input X [N x Din], 4 sparse core features determine nonlinear parity/epistasis y,
 *      embedded in (Din - 4) high-variance noisy/correlated decoy flank features.
 *      Architecture:
 *        h = ReLU(W1 x + b1) in R^H,
 *        y_hat = W2 h + b2 in R^1, 0.5*MSE loss.
 *
 * Supports:
 *   - Exact inverted Dropout on hidden activations h (scale 1/(1-p_drop))
 *   - Feature-space Push-Pull Flow on hidden activations h:
 *       Pull (forced correlation): 0.5/(N*H) * sum_i ||h_i - mu_{g(i)}||^2
 *       Push (forced anti-correlation): 0.5/(H*(H-1)) * sum_{k!=l} Cov(h_k, h_l)^2
 *   - Decoupled AdamW with independent Encoder (E, W1, b1) vs Decoder (W2, b2)
 *     flow rates (lr_enc, lr_dec) and optional Grokfast slow-gradient EMA amplification.
 *
 * Compile: gcc -O3 -march=native -fopenmp -shared -fPIC wormhole_kernel.c -lm -o libwormhole.so
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* Deterministic xorshift64* PRNG for fast C-side Dropout masks */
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

/*
 * Add exact analytical Pull (same-group correlation) and Push (off-diagonal
 * covariance anti-correlation) gradients into dh [N x H], and return total aux loss.
 */
static double add_push_pull_grad(
    int N, int H, int n_groups,
    const double *h,          /* [N x H] */
    const int32_t *group_ids, /* [N] in 0..n_groups-1 (can be NULL if beta_pull==0) */
    double beta_pull,
    double beta_push,
    double *dh                /* [N x H], accumulated into */
) {
    double aux_loss = 0.0;

    if (beta_pull > 0.0 && group_ids != NULL && n_groups > 0) {
        double *mu = (double *)calloc((size_t)n_groups * H, sizeof(double));
        int *cnt = (int *)calloc((size_t)n_groups, sizeof(int));
        for (int i = 0; i < N; ++i) {
            int g = group_ids[i];
            cnt[g] += 1;
            const double *hi = h + i * H;
            double *mug = mu + g * H;
            for (int k = 0; k < H; ++k) mug[k] += hi[k];
        }
        for (int g = 0; g < n_groups; ++g) {
            if (cnt[g] > 0) {
                double inv_c = 1.0 / (double)cnt[g];
                double *mug = mu + g * H;
                for (int k = 0; k < H; ++k) mug[k] *= inv_c;
            }
        }
        double scale = beta_pull / ((double)N * (double)H);
        double sq = 0.0;
        for (int i = 0; i < N; ++i) {
            int g = group_ids[i];
            const double *hi = h + i * H;
            const double *mug = mu + g * H;
            double *dhi = dh + i * H;
            for (int k = 0; k < H; ++k) {
                double diff = hi[k] - mug[k];
                sq += diff * diff;
                dhi[k] += scale * diff;
            }
        }
        aux_loss += 0.5 * scale * sq;
        free(mu);
        free(cnt);
    }

    if (beta_push > 0.0 && H > 1) {
        double *hbar = (double *)calloc((size_t)H, sizeof(double));
        double *hc = (double *)malloc(sizeof(double) * (size_t)N * H);
        double *C = (double *)calloc((size_t)H * H, sizeof(double));
        double inv_N = 1.0 / (double)N;

        for (int i = 0; i < N; ++i) {
            const double *hi = h + i * H;
            for (int k = 0; k < H; ++k) hbar[k] += hi[k];
        }
        for (int k = 0; k < H; ++k) hbar[k] *= inv_N;

        for (int i = 0; i < N; ++i) {
            const double *hi = h + i * H;
            double *hci = hc + i * H;
            for (int k = 0; k < H; ++k) hci[k] = hi[k] - hbar[k];
        }

        /* C[k, l] = (1/N) sum_i hc[i, k] * hc[i, l] */
        for (int i = 0; i < N; ++i) {
            const double *hci = hc + i * H;
            for (int k = 0; k < H; ++k) {
                double v = hci[k] * inv_N;
                double *Ck = C + k * H;
                for (int l = 0; l < H; ++l) Ck[l] += v * hci[l];
            }
        }

        double denom = (double)H * (double)(H - 1);
        double off_sq = 0.0;
        for (int k = 0; k < H; ++k) {
            C[k * H + k] = 0.0;
            for (int l = 0; l < H; ++l) {
                double ckl = C[k * H + l];
                off_sq += ckl * ckl;
            }
        }
        aux_loss += 0.5 * beta_push * off_sq / denom;

        double g_scale = 2.0 * beta_push * inv_N / denom;
        for (int i = 0; i < N; ++i) {
            const double *hci = hc + i * H;
            double *dhi = dh + i * H;
            for (int k = 0; k < H; ++k) {
                const double *Ck = C + k * H;
                double acc = 0.0;
                for (int l = 0; l < H; ++l) acc += Ck[l] * hci[l];
                dhi[k] += g_scale * acc;
            }
        }

        free(hbar);
        free(hc);
        free(C);
    }

    return aux_loss;
}

/* ============================================================================
 * TESTBED 1: Modular Addition (a + b) mod p
 * ============================================================================ */

double modadd_forward_backward(
    int N, int p, int D, int H,
    const int32_t *a_idx,     /* [N] */
    const int32_t *b_idx,     /* [N] */
    const int32_t *y_idx,     /* [N] */
    const int32_t *pull_grp,  /* [N] (can be y_idx or permuted null) */
    const double *E,          /* [p x D] */
    const double *W1,         /* [H x 2D] */
    const double *b1,         /* [H] */
    const double *W2,         /* [p x H] */
    const double *b2,         /* [p] */
    double p_drop,
    uint64_t rng_seed,
    double beta_pull,
    double beta_push,
    int compute_grad,
    double *acc_out,          /* [1] accuracy */
    double *gE,               /* [p x D] */
    double *gW1,              /* [H x 2D] */
    double *gb1,              /* [H] */
    double *gW2,              /* [p x H] */
    double *gb2               /* [p] */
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

    /* Generate dropout mask deterministically outside parallel region */
    for (int i = 0; i < N * H; ++i) {
        if (p_drop > 0.0) {
            dmask[i] = (rand_u01(&rng) >= p_drop) ? drop_scale : 0.0;
        } else {
            dmask[i] = 1.0;
        }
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

    if (!compute_grad) {
        free(h); free(h_pre); free(dmask); free(probs);
        return ce_loss;
    }

    double *dh = (double *)calloc((size_t)N * H, sizeof(double));
    const double inv_N = 1.0 / (double)N;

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

    /* Add Push-Pull feature-space flow gradient onto dh (before ReLU/dropout?
     * Applied on post-ReLU h so it shapes the actual hidden representation!) */
    double aux_loss = add_push_pull_grad(N, H, p, h, pull_grp, beta_pull, beta_push, dh);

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
    return ce_loss + aux_loss;
}


/* ============================================================================
 * TESTBED 2: Fragmented Sequence-Grammar + High-Variance Correlated Decoy Flanks
 * ============================================================================ */

double seqtrap_forward_backward(
    int N, int Din, int H,
    const double *X,          /* [N x Din] */
    const double *y_true,     /* [N] */
    const int32_t *pull_grp,  /* [N] in 0..n_groups-1 */
    int n_groups,
    const double *W1,         /* [H x Din] */
    const double *b1,         /* [H] */
    const double *W2,         /* [H] */
    double b2,
    double p_drop,
    uint64_t rng_seed,
    double beta_pull,
    double beta_push,
    int compute_grad,
    double *mse_out,          /* [1] pure MSE */
    double *gW1,              /* [H x Din] */
    double *gb1,              /* [H] */
    double *gW2,              /* [H] */
    double *gb2               /* [1] */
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

    if (!compute_grad) {
        free(h); free(h_pre); free(dmask); free(y_hat);
        return half_mse;
    }

    double *dh = (double *)calloc((size_t)N * H, sizeof(double));
    const double inv_N = 1.0 / (double)N;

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

    double aux_loss = add_push_pull_grad(N, H, n_groups, h, pull_grp, beta_pull, beta_push, dh);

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
    return half_mse + aux_loss;
}


/*
 * Fast C-side decoupled AdamW + optional Grokfast EMA step on a contiguous parameter buffer.
 */
void adamw_grokfast_step(
    int n_params,
    double *param,
    const double *grad,
    double *m_buf,
    double *v_buf,
    double *ema_buf,   /* Grokfast slow-gradient EMA buffer (can be NULL) */
    double lr,
    double wd,
    double b1,
    double b2,
    double eps,
    int step_t,
    double gf_alpha,   /* e.g. 0.98 if Grokfast enabled, else 0.0 */
    double gf_lam      /* e.g. 2.0 if Grokfast enabled, else 0.0 */
) {
    double bc1 = 1.0 - pow(b1, (double)step_t);
    double bc2 = 1.0 - pow(b2, (double)step_t);
    for (int i = 0; i < n_params; ++i) {
        double g = grad[i];
        if (ema_buf != NULL && gf_lam > 0.0) {
            double e = gf_alpha * ema_buf[i] + (1.0 - gf_alpha) * g;
            ema_buf[i] = e;
            g = g + gf_lam * e;
        }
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
