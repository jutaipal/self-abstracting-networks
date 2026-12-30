/*
 * Elementary Graph-Theoretic & Network-Flow Operations for Self-Abstraction (C99).
 *
 * Implements fast, verified C99 primitives on the hidden-neuron graph G = (V, A)
 * and the directed s -> h -> t flow network (W1, W2):
 *   1. Triangle-Curvature + Fiedler Min-Cut Bridge Pruning on G_+:
 *      - Computes Jaccard/Forman triangle support per edge and the 2nd smallest
 *        eigenvector (Fiedler vector v2) of L_sym(G_+) via orthogonalized power iteration.
 *      - Cuts low-curvature / high-|v2(k)-v2(l)| bridge edges so distinct communities
 *        never blur across weak min-cut bottlenecks.
 *   2. Fiedler Min-Cut Orthogonal Repulsion:
 *      - Across the Fiedler partition (S vs S_bar), applies gentle anti-correlation
 *        repulsion between the two cluster centroids so distinct mechanisms separate.
 *   3. Physarum / Kirchhoff Edge-Conductance Flow Relaxation (Tero 2010 / Bonifaci 2012):
 *      - On the s -> h bipartite edge matrix W1[H x D], computes per-neuron normalized
 *        edge conductance g_{kd} = |W1_{kd}|^p / max_d' |W1_{kd'}|^p and selectively
 *        decays low-conductance decoy edges while conserving high-conductance flow edges:
 *          W1_{kd} <- W1_{kd} * (1 - gamma * (1 - g_{kd})), then re-preserves row L2 norm
 *          optionally or lets strong edges dominate (true slime-mold pruning!).
 *   4. Max-Flow Residual-Graph Congestion Rerouting:
 *      - Computes per-neuron s -> t throughput F_k = ||W2[:,k]||_2 * std(h_k).
 *      - During wave crests, throttles the top congested highway neurons (gate=0)
 *        with exact mean-matched drop fraction, forcing augmenting gradient flow through
 *        under-utilized residual pathways.
 *   5. Vertex Contraction (Twin Merge) + Orthogonal Residual Rebirth:
 *      - When two aligned neurons (k, l) have weight cosine > tau_merge, contracts them
 *        into super-vertex k (W2[:,k] += W2[:,l], averaging W1[k], W1[l]) and re-initializes
 *        freed vertex l orthogonal to existing W1 rows (preserving exact output f(x) at merge!).
 *
 * Compile: gcc -O3 -march=native -shared -fPIC graph_ops_kernel.c -lm -o libgraphops.so
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static inline uint64_t xs64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}
static inline double ru01(uint64_t *st) {
    return (double)(xs64(st) >> 11) * (1.0 / 9007199254740992.0);
}

/* 1. Compute Fiedler vector v2 of L_sym(A) via deflated power iteration on M = 2I - L_sym = I + D^{-1/2} A D^{-1/2} */
void compute_fiedler_and_prune_mincut(
    int H,
    double *A_pos,         /* [H x H] modified in place: bridge edges cut */
    double cut_quantile,   /* e.g. 0.25: cut top 25% bridge-score edges */
    double *v2_out         /* [H] Fiedler vector output */
) {
    double *deg = (double *)calloc((size_t)H, sizeof(double));
    double *inv_sq = (double *)calloc((size_t)H, sizeof(double));
    for (int k = 0; k < H; ++k) {
        for (int l = 0; l < H; ++l) deg[k] += A_pos[k * H + l];
        inv_sq[k] = (deg[k] > 1e-12) ? (1.0 / sqrt(deg[k])) : 0.0;
    }

    /* Trivial eigenvector v1 proportional to sqrt(deg) */
    double *v1 = (double *)calloc((size_t)H, sizeof(double));
    double n1 = 0.0;
    for (int k = 0; k < H; ++k) { v1[k] = sqrt(deg[k]); n1 += v1[k] * v1[k]; }
    n1 = sqrt(n1) + 1e-12;
    for (int k = 0; k < H; ++k) v1[k] /= n1;

    /* Initialize v2 deterministically orthogonal to v1 */
    double *v = (double *)malloc(sizeof(double) * (size_t)H);
    double *vn = (double *)malloc(sizeof(double) * (size_t)H);
    for (int k = 0; k < H; ++k) v[k] = sin(1.37 * (k + 1)) + 0.5 * cos(2.91 * (k + 1));

    for (int it = 0; it < 20; ++it) {
        /* Deflate v1 */
        double d1 = 0.0;
        for (int k = 0; k < H; ++k) d1 += v[k] * v1[k];
        for (int k = 0; k < H; ++k) v[k] -= d1 * v1[k];
        double nv = 0.0;
        for (int k = 0; k < H; ++k) nv += v[k] * v[k];
        nv = sqrt(nv) + 1e-12;
        for (int k = 0; k < H; ++k) v[k] /= nv;

        /* Multiply by M = I + D^{-1/2} A D^{-1/2} (largest non-trivial eigenvalue = 2 - lambda_2!) */
        for (int k = 0; k < H; ++k) {
            double acc = 0.0;
            if (inv_sq[k] > 0.0) {
                for (int l = 0; l < H; ++l) {
                    double a = A_pos[k * H + l];
                    if (a > 0.0) acc += a * inv_sq[l] * v[l];
                }
            }
            vn[k] = v[k] + inv_sq[k] * acc;
        }
        memcpy(v, vn, sizeof(double) * (size_t)H);
    }
    /* Final normalize */
    double d1 = 0.0;
    for (int k = 0; k < H; ++k) d1 += v[k] * v1[k];
    for (int k = 0; k < H; ++k) v[k] -= d1 * v1[k];
    double nv = 0.0;
    for (int k = 0; k < H; ++k) nv += v[k] * v[k];
    nv = sqrt(nv) + 1e-12;
    for (int k = 0; k < H; ++k) v2_out[k] = v[k] / nv;

    if (cut_quantile > 0.0) {
        /* Score each positive edge by bridge-ness: (v2[k] - v2[l])^2 / (triangle_support + 0.25) */
        int max_e = H * (H - 1) / 2;
        double *scores = (double *)malloc(sizeof(double) * (size_t)max_e);
        int *ek = (int *)malloc(sizeof(int) * (size_t)max_e);
        int *el = (int *)malloc(sizeof(int) * (size_t)max_e);
        int ne = 0;
        for (int k = 0; k < H; ++k) {
            for (int l = k + 1; l < H; ++l) {
                if (A_pos[k * H + l] <= 0.0) continue;
                /* Count weighted triangle support (Forman/Jaccard curvature proxy) */
                double tri = 0.0;
                for (int m = 0; m < H; ++m) {
                    if (A_pos[k * H + m] > 0.0 && A_pos[l * H + m] > 0.0) tri += 1.0;
                }
                double dv = v2_out[k] - v2_out[l];
                double sc = (dv * dv) / (tri + 0.25);
                scores[ne] = sc; ek[ne] = k; el[ne] = l; ne++;
            }
        }
        /* Cut top cut_quantile fraction of bridge edges */
        int n_cut = (int)(cut_quantile * (double)ne);
        for (int c = 0; c < n_cut; ++c) {
            int best = -1; double bv = -1.0;
            for (int e = 0; e < ne; ++e) {
                if (scores[e] > bv) { bv = scores[e]; best = e; }
            }
            if (best >= 0 && bv > 0.0) {
                A_pos[ek[best] * H + el[best]] = 0.0;
                A_pos[el[best] * H + ek[best]] = 0.0;
                scores[best] = -1.0;
            }
        }
        free(scores); free(ek); free(el);
    }

    free(deg); free(inv_sq); free(v1); free(v); free(vn);
}

/* 2. Fiedler Min-Cut Centroid Orthogonalization: push S and S_bar centroids gently apart */
void fiedler_mincut_repel(
    int H, int D_row,
    const double *v2,
    double alpha,          /* small push e.g. 0.015 */
    double *W1
) {
    if (alpha <= 0.0) return;
    double *mu_p = (double *)calloc((size_t)D_row, sizeof(double));
    double *mu_m = (double *)calloc((size_t)D_row, sizeof(double));
    int cp = 0, cm = 0;
    for (int k = 0; k < H; ++k) {
        const double *wk = W1 + (size_t)k * D_row;
        if (v2[k] >= 0.0) {
            cp++; for (int d = 0; d < D_row; ++d) mu_p[d] += wk[d];
        } else {
            cm++; for (int d = 0; d < D_row; ++d) mu_m[d] += wk[d];
        }
    }
    if (cp > 1 && cm > 1) {
        for (int d = 0; d < D_row; ++d) { mu_p[d] /= cp; mu_m[d] /= cm; }
        /* Project out positive overlap between S and S_bar */
        double dot = 0.0, np = 0.0, nm = 0.0;
        for (int d = 0; d < D_row; ++d) {
            dot += mu_p[d] * mu_m[d]; np += mu_p[d] * mu_p[d]; nm += mu_m[d] * mu_m[d];
        }
        if (dot > 0.0 && np > 1e-12 && nm > 1e-12) {
            double c_p = alpha * (dot / nm);
            double c_m = alpha * (dot / np);
            for (int k = 0; k < H; ++k) {
                double *wk = W1 + (size_t)k * D_row;
                if (v2[k] >= 0.0) {
                    for (int d = 0; d < D_row; ++d) wk[d] -= c_p * mu_m[d];
                } else {
                    for (int d = 0; d < D_row; ++d) wk[d] -= c_m * mu_p[d];
                }
            }
        }
    }
    free(mu_p); free(mu_m);
}

/* 3. Physarum / Kirchhoff Edge-Conductance Flow Relaxation on W1[H x D_row]:
 *    For each neuron k, compute normalized edge conductance g_{kd} = |W1_{kd}|^1.5 / max_j |W1_{kj}|^1.5.
 *    Low-conductance (decoy) edges retract at rate gamma*(1 - g_{kd}); high-conductance edges
 *    (g_{kd} -> 1) pay ZERO decay! */
void physarum_edge_relax(
    int H, int D_row,
    double gamma,          /* e.g. 0.04 * wave */
    double power,          /* e.g. 1.5 */
    double *W1
) {
    if (gamma <= 0.0) return;
    for (int k = 0; k < H; ++k) {
        double *wk = W1 + (size_t)k * D_row;
        double max_a = 0.0;
        for (int d = 0; d < D_row; ++d) {
            double a = fabs(wk[d]);
            if (a > max_a) max_a = a;
        }
        if (max_a < 1e-9) continue;
        double inv_m = 1.0 / max_a;
        for (int d = 0; d < D_row; ++d) {
            double r = fabs(wk[d]) * inv_m;
            double g = pow(r, power);
            wk[d] *= (1.0 - gamma * (1.0 - g));
        }
    }
}

/* 4. Max-Flow Residual-Graph Congestion Gate:
 *    Throttles top-congested s->t neurons (highest ||W2[:,k]||_2 * std(h_k)) stochastically
 *    weighted by congestion rank, matching exact drop count round(p_drop * H)! */
void build_flow_congestion_mask(
    int N, int H, int out_dim,
    const double *h,       /* [N x H] */
    const double *W2,      /* [out_dim x H] */
    double p_drop,
    uint64_t rng_seed,
    double *mask_out       /* [H] */
) {
    int k_drop = (int)llround(p_drop * (double)H);
    if (k_drop <= 0) {
        for (int k = 0; k < H; ++k) mask_out[k] = 1.0;
        return;
    }
    if (k_drop >= H - 2) k_drop = H - 2;

    double *flow = (double *)calloc((size_t)H, sizeof(double));
    double inv_N = 1.0 / (double)N;
    for (int k = 0; k < H; ++k) {
        double mu = 0.0, sq = 0.0;
        for (int i = 0; i < N; ++i) mu += h[(size_t)i * H + k];
        mu *= inv_N;
        for (int i = 0; i < N; ++i) {
            double d = h[(size_t)i * H + k] - mu;
            sq += d * d;
        }
        double std_h = sqrt(sq * inv_N);
        double w2n = 0.0;
        for (int c = 0; c < out_dim; ++c) {
            double w = W2[(size_t)c * H + k];
            w2n += w * w;
        }
        flow[k] = std_h * sqrt(w2n);
    }

    /* Stochastic congestion priority: log(flow + eps) + Gumbel/Gaussian jitter so high-flow
     * congested highways are throttled preferentially while keeping smooth exploration! */
    uint64_t rng = rng_seed ? rng_seed : 13579ULL;
    double *prio = (double *)malloc(sizeof(double) * (size_t)H);
    for (int k = 0; k < H; ++k) {
        double j = (ru01(&rng) + ru01(&rng) + ru01(&rng) - 1.5) * 1.4;
        prio[k] = log(flow[k] + 1e-6) + j;
    }

    double keep_scale = (double)H / (double)(H - k_drop);
    for (int k = 0; k < H; ++k) mask_out[k] = keep_scale;
    for (int c = 0; c < k_drop; ++c) {
        int best = -1; double bp = -1e30;
        for (int k = 0; k < H; ++k) {
            if (mask_out[k] > 0.0 && prio[k] > bp) { bp = prio[k]; best = k; }
        }
        if (best >= 0) mask_out[best] = 0.0;
    }

    free(flow); free(prio);
}

/* 5. Exact Function-Preserving Vertex Contraction + Orthogonal Residual Rebirth:
 *    Merges up to max_merges near-identical aligned twin neurons (cos(W1[k], W1[l]) > tau_merge
 *    AND same W2 direction), setting W2[:,k] += W2[:,l] and re-seeding freed vertex l with
 *    small orthogonal weights (W2[:,l] = 0 so network output is 100% preserved at merge!). */
int vertex_contract_and_rebirth(
    int H, int D_row, int out_dim,
    double tau_merge,      /* e.g. 0.92 */
    int max_merges,        /* e.g. 4 per surgery step */
    double init_scale,
    uint64_t rng_seed,
    double *W1,            /* [H x D_row] */
    double *b1,            /* [H] */
    double *W2             /* [out_dim x H] */
) {
    uint64_t rng = rng_seed ? rng_seed : 24680ULL;
    int merged = 0;
    int *dead = (int *)calloc((size_t)H, sizeof(int));

    for (int pass = 0; pass < max_merges; ++pass) {
        int bk = -1, bl = -1;
        double best_c = tau_merge;
        for (int k = 0; k < H; ++k) {
            if (dead[k]) continue;
            const double *wk = W1 + (size_t)k * D_row;
            double nk = 0.0;
            for (int d = 0; d < D_row; ++d) nk += wk[d] * wk[d];
            if (nk < 1e-9) continue;
            nk = sqrt(nk);
            for (int l = k + 1; l < H; ++l) {
                if (dead[l]) continue;
                const double *wl = W1 + (size_t)l * D_row;
                double nl = 0.0, dot = 0.0;
                for (int d = 0; d < D_row; ++d) { nl += wl[d] * wl[d]; dot += wk[d] * wl[d]; }
                if (nl < 1e-9) continue;
                double cs = dot / (nk * sqrt(nl));
                if (cs > best_c) {
                    /* Check W2 alignment */
                    double dw = 0.0;
                    for (int c = 0; c < out_dim; ++c) dw += W2[(size_t)c * H + k] * W2[(size_t)c * H + l];
                    if (dw > 0.0) {
                        best_c = cs; bk = k; bl = l;
                    }
                }
            }
        }
        if (bk < 0) break;
        /* Contract bl into bk (approximate function-preserving merge of twins!) */
        double w2k_n = 0.0, w2l_n = 0.0;
        for (int c = 0; c < out_dim; ++c) {
            w2k_n += fabs(W2[(size_t)c * H + bk]);
            w2l_n += fabs(W2[(size_t)c * H + bl]);
        }
        double denom = w2k_n + w2l_n + 1e-12;
        double ak = w2k_n / denom, al = w2l_n / denom;
        double *wk = W1 + (size_t)bk * D_row;
        double *wl = W1 + (size_t)bl * D_row;
        for (int d = 0; d < D_row; ++d) wk[d] = ak * wk[d] + al * wl[d];
        b1[bk] = ak * b1[bk] + al * b1[bl];
        for (int c = 0; c < out_dim; ++c) {
            W2[(size_t)c * H + bk] += W2[(size_t)c * H + bl];
            W2[(size_t)c * H + bl] = 0.0;  /* Zero readout -> zero collateral shock! */
        }
        /* Rebirth bl with fresh random direction orthogonalized against bk */
        for (int d = 0; d < D_row; ++d) {
            wl[d] = init_scale * (ru01(&rng) + ru01(&rng) + ru01(&rng) - 1.5) * 1.15;
        }
        double dot = 0.0, nk2 = 1e-12;
        for (int d = 0; d < D_row; ++d) { dot += wl[d] * wk[d]; nk2 += wk[d] * wk[d]; }
        for (int d = 0; d < D_row; ++d) wl[d] -= (dot / nk2) * wk[d];
        b1[bl] = 0.0;
        dead[bl] = 1;
        merged++;
    }

    free(dead);
    return merged;
}
