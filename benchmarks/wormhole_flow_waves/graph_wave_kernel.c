/*
 * Signed-Graph Wave Gating & Graph-Laplacian Weight Relaxation C99 Kernel.
 *
 * Extends flowvar_kernel.c with:
 *   1. Deterministic neuron-level custom gate vector mask_h[H] (for Signed-Graph Wave Gating
 *      where m_k(t) is driven by the damped wave equation on the network's Signed Graph
 *      Laplacian L_signed = I - D^{-1/2}(A^+ - A^-)D^{-1/2}).
 *   2. Fast extraction of hidden activation matrices h[N x H] to construct functional
 *      co-activity graph G_+ (redundancy/pooling) and output-flow cancellation graph G_-
 *      (memorization/anti-correlation).
 *   3. Exact C-side damped leapfrog Signed-Graph Wave integrator + random-walk Graph
 *      Laplacian weight relaxation on G_+ (preserving L_+ 1 = 0 cluster consensus while
 *      exponentially damping within-cluster decoy noise).
 *
 * Compile: gcc -O3 -march=native -shared -fPIC graph_wave_kernel.c -lm -o libgraphwave.so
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
 * SeqTrap forward/backward with optional per-neuron wave mask_h[H] and h_out[N*H]
 * ============================================================================ */

double seqtrap_gw_fb(
    int N, int Din, int H,
    const double *X,
    const double *y_true,
    const double *W1,
    const double *b1,
    const double *W2,
    double b2,
    double p_drop,            /* Used only if mask_h == NULL */
    uint64_t rng_seed,
    const double *mask_h,     /* Optional [H] per-neuron wave gate (NULL => use p_drop) */
    int compute_grad,
    double *mse_out,
    double *h_out,            /* Optional [N*H] unmasked post-ReLU h for graph construction */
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

    if (mask_h != NULL) {
        for (int i = 0; i < N; ++i) {
            memcpy(dmask + (size_t)i * H, mask_h, sizeof(double) * (size_t)H);
        }
    } else {
        for (int i = 0; i < N * H; ++i) {
            dmask[i] = (p_drop > 0.0) ? ((rand_u01(&rng) >= p_drop) ? drop_scale : 0.0) : 1.0;
        }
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
            double h_raw = acc > 0.0 ? acc : 0.0;
            if (h_out != NULL) h_out[(size_t)i * H + k] = h_raw;
            double hk = h_raw * mi[k];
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

    const double inv_N = 1.0 / (double)N;
    for (int i = 0; i < N; ++i) {
        double dy = (y_hat[i] - y_true[i]) * inv_N;
        *gb2 += dy;
        const double *xi = X + (size_t)i * Din;
        const double *hi = h + (size_t)i * H;
        const double *hpi = h_pre + (size_t)i * H;
        const double *mi = dmask + (size_t)i * H;
        for (int k = 0; k < H; ++k) {
            gW2[k] += dy * hi[k];
            if (hpi[k] <= 0.0 || mi[k] == 0.0) continue;
            double dz = dy * W2[k] * mi[k];
            gb1[k] += dz;
            double *gw1k = gW1 + (size_t)k * Din;
            for (int d = 0; d < Din; ++d) gw1k[d] += dz * xi[d];
        }
    }

    free(h); free(h_pre); free(dmask); free(y_hat);
    return half_mse;
}


/* ============================================================================
 * ModAdd forward/backward with optional per-neuron wave mask_h[H] and h_out[N*H]
 * ============================================================================ */

double modadd_gw_fb(
    int N, int p, int D, int H,
    const int32_t *a_idx,
    const int32_t *b_idx,
    const int32_t *y_idx,
    const double *E,
    const double *W1,
    const double *b1,
    const double *W2,
    const double *b2,
    double p_drop,
    uint64_t rng_seed,
    const double *mask_h,
    int compute_grad,
    double *acc_out,
    double *h_out,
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

    if (mask_h != NULL) {
        for (int i = 0; i < N; ++i) {
            memcpy(dmask + (size_t)i * H, mask_h, sizeof(double) * (size_t)H);
        }
    } else {
        for (int i = 0; i < N * H; ++i) {
            dmask[i] = (p_drop > 0.0) ? ((rand_u01(&rng) >= p_drop) ? drop_scale : 0.0) : 1.0;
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
            double h_raw = acc > 0.0 ? acc : 0.0;
            if (h_out != NULL) h_out[(size_t)i * H + k] = h_raw;
            hi[k] = h_raw * mi[k];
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
    return ce_loss;
}


/* ============================================================================
 * Build Signed Functional Graph (A_pos[H*H], A_neg[H*H]) from h[N*H] & W2[out_dim*H]
 *   - A_pos: sparse top-K redundancy/pooling edges (corr(h_k, h_l) > tau_pos & aligned W2)
 *   - A_neg: sparse top-K memorizing-cancellation edges (output flows anti-correlated!)
 *   - If permute_seed != 0: randomly permutes vertex labels of BOTH graphs (exact topology null!)
 * ============================================================================ */

void build_signed_graph(
    int N, int H, int out_dim,
    const double *h,          /* [N x H] */
    const double *W2,         /* [out_dim x H] */
    double tau_pos,
    double tau_neg,
    int top_k,
    uint64_t permute_seed,    /* 0 => true graph; nonzero => random vertex permutation null */
    double *A_pos,            /* [H x H] symmetric >= 0 */
    double *A_neg             /* [H x H] symmetric >= 0 */
) {
    memset(A_pos, 0, sizeof(double) * (size_t)H * H);
    memset(A_neg, 0, sizeof(double) * (size_t)H * H);

    double *hbar = (double *)calloc((size_t)H, sizeof(double));
    double *hnorm = (double *)calloc((size_t)H, sizeof(double));
    double *hc = (double *)malloc(sizeof(double) * (size_t)N * H);
    const double inv_N = 1.0 / (double)N;

    for (int i = 0; i < N; ++i) {
        const double *hi = h + (size_t)i * H;
        for (int k = 0; k < H; ++k) hbar[k] += hi[k];
    }
    for (int k = 0; k < H; ++k) hbar[k] *= inv_N;
    for (int i = 0; i < N; ++i) {
        const double *hi = h + (size_t)i * H;
        double *hci = hc + (size_t)i * H;
        for (int k = 0; k < H; ++k) {
            double d = hi[k] - hbar[k];
            hci[k] = d;
            hnorm[k] += d * d;
        }
    }
    for (int k = 0; k < H; ++k) hnorm[k] = sqrt(hnorm[k]);

    /* W2 column alignment cosine: w2_cos[k, l] in [-1, 1] */
    double *w2n = (double *)calloc((size_t)H, sizeof(double));
    for (int c = 0; c < out_dim; ++c) {
        const double *w2c = W2 + (size_t)c * H;
        for (int k = 0; k < H; ++k) w2n[k] += w2c[k] * w2c[k];
    }
    for (int k = 0; k < H; ++k) w2n[k] = sqrt(w2n[k]);

    double *raw_pos = (double *)calloc((size_t)H * H, sizeof(double));
    double *raw_neg = (double *)calloc((size_t)H * H, sizeof(double));

    for (int k = 0; k < H; ++k) {
        if (hnorm[k] < 1e-9 || w2n[k] < 1e-9) continue;
        for (int l = k + 1; l < H; ++l) {
            if (hnorm[l] < 1e-9 || w2n[l] < 1e-9) continue;
            double dot_h = 0.0;
            for (int i = 0; i < N; ++i) dot_h += hc[(size_t)i * H + k] * hc[(size_t)i * H + l];
            double corr_h = dot_h / (hnorm[k] * hnorm[l]);

            double dot_w = 0.0;
            for (int c = 0; c < out_dim; ++c) dot_w += W2[(size_t)c * H + k] * W2[(size_t)c * H + l];
            double cos_w = dot_w / (w2n[k] * w2n[l]);

            /* Positive edge: redundant feature (high activation corr AND aligned readout) */
            if (corr_h > tau_pos && cos_w > 0.15) {
                double val = (corr_h - tau_pos) * cos_w;
                raw_pos[k * H + l] = val;
                raw_pos[l * H + k] = val;
            }
            /* Negative edge: memorizing cancellation (output flows f_k, f_l anti-correlated:
             * either corr_h > 0 with opposite W2, OR corr_h < 0 with same-sign W2!) */
            double flow_corr = corr_h * cos_w;
            if (-flow_corr > tau_neg) {
                double val = (-flow_corr - tau_neg);
                raw_neg[k * H + l] = val;
                raw_neg[l * H + k] = val;
            }
        }
    }

    /* Sparsify to top_k neighbors per vertex and symmetrize */
    int *perm = (int *)malloc(sizeof(int) * (size_t)H);
    for (int k = 0; k < H; ++k) perm[k] = k;
    if (permute_seed != 0) {
        uint64_t rng = permute_seed;
        for (int k = H - 1; k > 0; --k) {
            int j = (int)(xorshift64(&rng) % (uint64_t)(k + 1));
            int tmp = perm[k]; perm[k] = perm[j]; perm[j] = tmp;
        }
    }

    for (int mode = 0; mode < 2; ++mode) {
        const double *src = (mode == 0) ? raw_pos : raw_neg;
        double *dst = (mode == 0) ? A_pos : A_neg;
        for (int k = 0; k < H; ++k) {
            /* Select top_k entries in row k */
            for (int r = 0; r < top_k; ++r) {
                int best_l = -1;
                double best_v = 0.0;
                for (int l = 0; l < H; ++l) {
                    double v = src[k * H + l];
                    if (v > best_v && dst[perm[k] * H + perm[l]] == 0.0) {
                        best_v = v; best_l = l;
                    }
                }
                if (best_l >= 0) {
                    int pk = perm[k], pl = perm[best_l];
                    dst[pk * H + pl] = best_v;
                    dst[pl * H + pk] = best_v;
                }
            }
        }
    }

    free(hbar); free(hnorm); free(hc); free(w2n); free(raw_pos); free(raw_neg); free(perm);
}


/* ============================================================================
 * Random-Walk Graph Laplacian Weight Relaxation on G_+:
 *   w_k <- (1 - gamma) * w_k + gamma * (sum_l A_pos[k,l] w_l) / d_k   (if d_k > 0)
 * Strictly preserves isolated rare neurons (d_k == 0) and cluster consensus (L 1 = 0)!
 * ============================================================================ */

void graph_laplacian_relax_weights(
    int H, int D_row,
    const double *A_pos,      /* [H x H] */
    double gamma,             /* in [0, 0.5] */
    double *W1,               /* [H x D_row] */
    double *b1                /* [H] */
) {
    if (gamma <= 0.0) return;
    double *W_new = (double *)malloc(sizeof(double) * (size_t)H * D_row);
    double *b_new = (double *)malloc(sizeof(double) * (size_t)H);
    memcpy(W_new, W1, sizeof(double) * (size_t)H * D_row);
    memcpy(b_new, b1, sizeof(double) * (size_t)H);

    for (int k = 0; k < H; ++k) {
        double deg = 0.0;
        const double *Ak = A_pos + (size_t)k * H;
        for (int l = 0; l < H; ++l) deg += Ak[l];
        if (deg < 1e-12) continue;  /* Unique/rare neuron: ZERO perturbation! */

        double inv_d = 1.0 / deg;
        double *wk_out = W_new + (size_t)k * D_row;
        const double *wk_in = W1 + (size_t)k * D_row;
        double b_avg = 0.0;
        for (int d = 0; d < D_row; ++d) wk_out[d] = 0.0;
        for (int l = 0; l < H; ++l) {
            double a = Ak[l];
            if (a <= 0.0) continue;
            double wt = a * inv_d;
            b_avg += wt * b1[l];
            const double *wl = W1 + (size_t)l * D_row;
            for (int d = 0; d < D_row; ++d) wk_out[d] += wt * wl[d];
        }
        for (int d = 0; d < D_row; ++d) wk_out[d] = (1.0 - gamma) * wk_in[d] + gamma * wk_out[d];
        b_new[k] = (1.0 - gamma) * b1[k] + gamma * b_avg;
    }

    memcpy(W1, W_new, sizeof(double) * (size_t)H * D_row);
    memcpy(b1, b_new, sizeof(double) * (size_t)H);
    free(W_new); free(b_new);
}


/* ============================================================================
 * Damped Symplectic Signed-Graph Wave Integrator:
 *   v <- (1 - zeta) * v - c2 * (L_sym_signed * u) + noise_amp * xi
 *   u <- u + v   (renormalized to unit RMS)
 * where L_sym_signed = I - D^{-1/2} (A_pos - A_neg) D^{-1/2} has spectrum in [0, 2]!
 * ============================================================================ */

void signed_graph_wave_step(
    int H,
    const double *A_pos,
    const double *A_neg,
    double c2,
    double zeta,
    double noise_amp,
    uint64_t rng_seed,
    double *u,
    double *vel
) {
    double *inv_sqd = (double *)malloc(sizeof(double) * (size_t)H);
    for (int k = 0; k < H; ++k) {
        double deg = 0.0;
        for (int l = 0; l < H; ++l) deg += A_pos[k * H + l] + A_neg[k * H + l];
        inv_sqd[k] = (deg > 1e-12) ? (1.0 / sqrt(deg)) : 0.0;
    }

    uint64_t rng = rng_seed ? rng_seed : 77777ULL;
    double *Lu = (double *)malloc(sizeof(double) * (size_t)H);
    for (int k = 0; k < H; ++k) {
        if (inv_sqd[k] == 0.0) {
            Lu[k] = 0.0;
            continue;
        }
        double acc = 0.0;
        for (int l = 0; l < H; ++l) {
            double s = A_pos[k * H + l] - A_neg[k * H + l];
            if (s != 0.0) acc += s * inv_sqd[l] * u[l];
        }
        Lu[k] = u[k] - inv_sqd[k] * acc;
    }

    double rms = 0.0;
    for (int k = 0; k < H; ++k) {
        /* Box-Muller-free fast uniform-sum approx Gaussian mean 0, var 1 */
        double xi = (rand_u01(&rng) + rand_u01(&rng) + rand_u01(&rng) - 1.5) * 2.0;
        vel[k] = (1.0 - zeta) * vel[k] - c2 * Lu[k] + noise_amp * xi;
        u[k] += vel[k];
        rms += u[k] * u[k];
    }
    rms = sqrt(rms / (double)H) + 1e-9;
    for (int k = 0; k < H; ++k) {
        u[k] /= rms;
        vel[k] /= rms;
    }

    free(inv_sqd); free(Lu);
}

void adamw_gw_step(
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
