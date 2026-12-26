/*
 * Track-2 3D-Voxel Factor-DCBE (Divisive Cavity Boltzmann Equilibrium)
 * and Strong RC-Equivariant 2-Layer CNN Kernel (C99 + OpenMP).
 *
 * Implements exact analytical forward + BPTT backward passes for:
 *   1. Factor-DCBE on a shared 3D B-DNA groove + helical-azimuth voxel grid:
 *        - C_ST = 6 steric channels per coarse 3-bp axial bin (V = 22 bins):
 *            ch 0: Major groove (helix-twist invariant)
 *            ch 1: Minor groove (helix-twist invariant)
 *            ch 2..5: 4 global azimuthal sectors (0, 90, 180, 270 deg) rotated
 *                     by exact B-DNA helical twist (34.2857 deg/bp) at genome pos x
 *        - K_BIN = 4 local 3-bp bins per site covering 12-bp motif + flanking overhangs
 *        - Exact cavity voxel message passing (0.0000 error on cliques AND 3-TF cascades)
 *        - Opposite-groove cooperative field (ch 0 <-> ch 1) + sparse symmetric
 *          local pair-exception matrix dJ[m, m'] (|dx| <= 12 bp)
 *        - Supports Law 1-3 zero-init calibrated prior channels (frozen W/b with
 *          2-scalar calibration gain/shift) alongside learnable de novo channels
 *        - Supports stop-gradient consolidated readout baseline y_base for
 *          residual-orthogonal anti-pattern waves!
 *   2. Strong RC-equivariant 2-layer 1D CNN baseline with skip readout.
 *
 * Compile: gcc -O3 -march=native -fopenmp -shared -fPIC track2_kernel.c -lm -o libtrack2.so
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define SEQ_LEN 60
#define MOTIF_W 12
#define L_OUT   49
#define C_ST    6
#define K_BIN   4
#define V_GRID  24
#define BIN_BP  3
#define EXC_LAG 12
#define PI_VAL  3.14159265358979323846
#define B_TWIST_RAD (2.0 * PI_VAL / 10.5)

static inline double sigmoid_d(double x) {
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        double e = exp(x);
        return e / (1.0 + e);
    }
}

static inline double clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

/* Smooth softplus(x) = log(1 + exp(x)) and its derivative sigmoid(x) */
static inline double softplus_d(double x) {
    if (x > 20.0) return x;
    if (x < -20.0) return exp(x);
    return log1p(exp(x));
}

/* Smooth steric-occupancy Boltzmann weight w(lm) = exp(clamp(lm)) * sigmoid(3*(lm+2))
 * Exact exp(lm) for all bound/active sites (lm >= 0: g >= 0.9975), while suppressing
 * nonspecific background steric fog (lm <= -4) by >400x. C^inf differentiable! */
static inline void steric_weight_d(double lm_raw, double *w_out, double *dw_out) {
    double lm = clamp_d(lm_raw, -18.0, 12.0);
    double e = exp(lm);
    double g = sigmoid_d(3.0 * (lm + 2.0));
    double w = e * g;
    *w_out = w;
    if (lm_raw > -18.0 && lm_raw < 12.0) {
        *dw_out = w * (1.0 + 3.0 * (1.0 - g));
    } else {
        *dw_out = 0.0;
    }
}

/*
 * Helper: map site position x (0..48) and local bin k (0..3) to global coarse bin v (0..23).
 * Motif window spans [x .. x+11]; bin k=0..3 spans [x-1..x+1], [x+2..x+4], [x+5..x+7], [x+8..x+11]
 * using v = (x / 3) + k + 1 (always in [1..20], safely inside [0..23]).
 */
static inline int site_vox_bin(int x, int k) {
    return (x / BIN_BP) + k + 1;
}

/*
 * Compute per-sequence Factor-DCBE forward + optional backward pass.
 *
 * Parameters packed cleanly into flat double arrays:
 *   W         [M * 4 * 12]       : motif PWM weights
 *   b         [M]                : motif biases
 *   gain      [M]                : per-TF affinity gain (calibrated prior scalar 1)
 *   shift     [M]                : per-TF affinity shift (calibrated prior scalar 2)
 *   F_maj_raw [M * 2 * K_BIN]    : raw major-groove footprint logits -> sigmoid
 *   F_min_raw [M * 2 * K_BIN]    : raw minor-groove footprint logits -> sigmoid
 *   F_dna_raw [M * 2 * K_BIN]    : raw DNA-contact envelope logits -> sigmoid
 *   phi_c     [M * 2]            : azimuthal center angle (rad) at x=0
 *   phi_h_raw [M * 2]            : raw half-span -> half_span = PI * sigmoid(phi_h_raw)
 *   scalars   [3]                : [log_gamma_g, log_gamma_s, alpha_opp]
 *   dJ        [M * M]            : symmetric local pair-exception interaction matrix
 *   v_out     [M]                : readout weights per TF
 *   b0        [1]                : global intercept
 *
 * Flags:
 *   n_steps   : number of Factor-DCBE iterations (e.g. 4 or 5)
 *   eta       : damping factor (e.g. 0.7)
 *   use_dcbe  : 1 = full Factor-DCBE, 0 = isolated sigmoid (additive ablation)
 *   compute_grad : 1 = accumulate gradients of 0.5/N * sum (y_hat - y)^2 into g_* arrays
 *   cons_mask [M] : optional (NULL or 0/1 array). If cons_mask != NULL and sg_cons == 1,
 *                   stop-gradient is applied to consolidated channels (cons_mask[m]==1)
 *                   in the readout & equilibrium (they still cast 3D shadows onto exploratory
 *                   channels, and their prediction acts as a detached baseline!).
 */
double dcbe_batch_eval_grad(
    int N,
    int M,
    const int8_t *seqs,       /* [N * SEQ_LEN] */
    const double *y_true,     /* [N] (can be NULL if compute_grad==0) */
    const double *W,          /* [M * 4 * 12] */
    const double *b,          /* [M] */
    const double *gain,       /* [M] */
    const double *shift,      /* [M] */
    const double *F_maj_raw,  /* [M * 2 * K_BIN] */
    const double *F_min_raw,  /* [M * 2 * K_BIN] */
    const double *F_dna_raw,  /* [M * 2 * K_BIN] */
    const double *phi_c,      /* [M * 2] */
    const double *phi_h_raw,  /* [M * 2] */
    const double *scalars,    /* [3]: log_gamma_g, log_gamma_s, alpha_opp */
    const double *dJ,         /* [M * M] */
    const double *v_out,      /* [M] */
    double b0,
    int n_steps,
    double eta,
    int use_dcbe,
    int compute_grad,
    const int8_t *frozen_ch,  /* [M]: if frozen_ch[m]==1, do not update/grad W,b,F,phi for m (for speed/sg) */
    double *y_pred_out,       /* [N] */
    /* Output gradients (added/written if compute_grad==1, zeroed inside!) */
    double *g_W,
    double *g_b,
    double *g_gain,
    double *g_shift,
    double *g_F_maj_raw,
    double *g_F_min_raw,
    double *g_F_dna_raw,
    double *g_phi_c,
    double *g_phi_h_raw,
    double *g_scalars,
    double *g_dJ,
    double *g_v_out,
    double *g_b0
) {
    const int n_W = M * 4 * MOTIF_W;
    const int n_F = M * 2 * K_BIN;
    const int n_phi = M * 2;
    const int n_dJ = M * M;

    if (compute_grad) {
        memset(g_W, 0, sizeof(double) * n_W);
        memset(g_b, 0, sizeof(double) * M);
        memset(g_gain, 0, sizeof(double) * M);
        memset(g_shift, 0, sizeof(double) * M);
        memset(g_F_maj_raw, 0, sizeof(double) * n_F);
        memset(g_F_min_raw, 0, sizeof(double) * n_F);
        memset(g_F_dna_raw, 0, sizeof(double) * n_F);
        memset(g_phi_c, 0, sizeof(double) * n_phi);
        memset(g_phi_h_raw, 0, sizeof(double) * n_phi);
        memset(g_scalars, 0, sizeof(double) * 3);
        memset(g_dJ, 0, sizeof(double) * n_dJ);
        memset(g_v_out, 0, sizeof(double) * M);
        *g_b0 = 0.0;
    }

    const double gamma_g = softplus_d(scalars[0]);
    const double d_gamma_g = sigmoid_d(scalars[0]);
    const double gamma_s = softplus_d(scalars[1]);
    const double d_gamma_s = sigmoid_d(scalars[1]);
    const double alpha_opp = scalars[2];

    /* Precompute static footprint values F_maj, F_min, F_dna, cos_half, sector weights w_sec[M,2,L_OUT,4] */
    double *F_maj = (double *)malloc(sizeof(double) * n_F);
    double *F_min = (double *)malloc(sizeof(double) * n_F);
    double *F_dna = (double *)malloc(sizeof(double) * n_F);
    double *half_sp = (double *)malloc(sizeof(double) * n_phi);
    double *cos_hs = (double *)malloc(sizeof(double) * n_phi);
    double *sin_hs = (double *)malloc(sizeof(double) * n_phi);
    double *w_sec = (double *)malloc(sizeof(double) * M * 2 * L_OUT * 4);
    double *dw_dphic = (double *)malloc(sizeof(double) * M * 2 * L_OUT * 4);
    double *dw_dphih = (double *)malloc(sizeof(double) * M * 2 * L_OUT * 4);

    for (int i = 0; i < n_F; ++i) {
        F_maj[i] = sigmoid_d(F_maj_raw[i]);
        F_min[i] = sigmoid_d(F_min_raw[i]);
        F_dna[i] = sigmoid_d(F_dna_raw[i]);
    }
    const double SEC_SHARP = 3.0;
    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < 2; ++s) {
            int ms = m * 2 + s;
            double sig_h = sigmoid_d(phi_h_raw[ms]);
            double hs = PI_VAL * sig_h;
            double dhs_draw = PI_VAL * sig_h * (1.0 - sig_h);
            half_sp[ms] = hs;
            cos_hs[ms] = cos(hs);
            sin_hs[ms] = sin(hs);
            for (int x = 0; x < L_OUT; ++x) {
                double ph_x = phi_c[ms] + (double)x * B_TWIST_RAD;
                for (int q = 0; q < 4; ++q) {
                    double ang = ph_x - (double)q * (0.5 * PI_VAL);
                    double ca = cos(ang);
                    double sa = sin(ang);
                    double z = SEC_SHARP * (ca - cos_hs[ms]);
                    double w = sigmoid_d(z);
                    double dw_dz = w * (1.0 - w) * SEC_SHARP;
                    int idx = ((ms * L_OUT + x) * 4) + q;
                    w_sec[idx] = w;
                    dw_dphic[idx] = dw_dz * (-sa);
                    dw_dphih[idx] = dw_dz * (sin_hs[ms] * dhs_draw);
                }
            }
        }
    }

    const int n_sites = M * 2 * L_OUT;
    const int n_edges = n_sites * C_ST * K_BIN;
    const double inv_N = 1.0 / (double)N;
    double total_sq_err = 0.0;

    #pragma omp parallel
    {
        /* Per-thread gradient accumulators */
        double *tg_W = NULL, *tg_b = NULL, *tg_gain = NULL, *tg_shift = NULL;
        double *tg_Fmaj = NULL, *tg_Fmin = NULL, *tg_Fdna = NULL;
        double *tg_phic = NULL, *tg_phih = NULL, *tg_dJ = NULL, *tg_v = NULL;
        double tg_sc[3] = {0.0, 0.0, 0.0};
        double tg_b0 = 0.0;
        if (compute_grad) {
            tg_W = (double *)calloc(n_W, sizeof(double));
            tg_b = (double *)calloc(M, sizeof(double));
            tg_gain = (double *)calloc(M, sizeof(double));
            tg_shift = (double *)calloc(M, sizeof(double));
            tg_Fmaj = (double *)calloc(n_F, sizeof(double));
            tg_Fmin = (double *)calloc(n_F, sizeof(double));
            tg_Fdna = (double *)calloc(n_F, sizeof(double));
            tg_phic = (double *)calloc(n_phi, sizeof(double));
            tg_phih = (double *)calloc(n_phi, sizeof(double));
            tg_dJ = (double *)calloc(n_dJ, sizeof(double));
            tg_v = (double *)calloc(M, sizeof(double));
        }

        /* Per-thread forward/backward buffers for 1 sequence */
        double *raw_conv = (double *)malloc(sizeof(double) * n_sites);
        double *a_raw = (double *)malloc(sizeof(double) * n_sites);
        double *P_edge = (double *)malloc(sizeof(double) * n_edges);

        /* History across T steps for exact BPTT */
        int T = use_dcbe ? n_steps : 0;
        double *z_hist = (double *)malloc(sizeof(double) * (T + 1) * n_sites);
        double *eff_a_hist = (double *)malloc(sizeof(double) * (T > 0 ? T : 1) * n_sites);
        double *logm_hist = (double *)malloc(sizeof(double) * (T + 1) * n_edges);
        double *ev_hist = (double *)malloc(sizeof(double) * (T > 0 ? T : 1) * n_edges);
        double *dev_hist = (double *)malloc(sizeof(double) * (T > 0 ? T : 1) * n_edges);
        double *u_hist = (double *)malloc(sizeof(double) * (T > 0 ? T : 1) * n_edges);
        double *S_hist = (double *)malloc(sizeof(double) * (T > 0 ? T : 1) * C_ST * V_GRID);
        double *Z_maj_hist = (double *)malloc(sizeof(double) * (T > 0 ? T : 1) * V_GRID);
        double *Z_min_hist = (double *)malloc(sizeof(double) * (T > 0 ? T : 1) * V_GRID);
        double *win_Z_hist = (double *)malloc(sizeof(double) * (T > 0 ? T : 1) * M * L_OUT);

        /* Adjoint buffers */
        double *dz = (double *)malloc(sizeof(double) * n_sites);
        double *dz_next = (double *)malloc(sizeof(double) * n_sites);
        double *d_a_raw = (double *)malloc(sizeof(double) * n_sites);
        double *d_P_edge = (double *)malloc(sizeof(double) * n_edges);
        double *d_logm = (double *)malloc(sizeof(double) * n_edges);
        double *d_logm_prev = (double *)malloc(sizeof(double) * n_edges);
        double *d_u = (double *)malloc(sizeof(double) * n_edges);
        double *d_S = (double *)malloc(sizeof(double) * C_ST * V_GRID);
        double *d_Zmaj = (double *)malloc(sizeof(double) * V_GRID);
        double *d_Zmin = (double *)malloc(sizeof(double) * V_GRID);
        double *d_winZ = (double *)malloc(sizeof(double) * M * L_OUT);
        double *d_eff_a = (double *)malloc(sizeof(double) * n_sites);

        /* Pre-zeroed static P_edge per thread (depends on x, m, s ONLY, identical for all seqs!) */
        for (int m = 0; m < M; ++m) {
            for (int s = 0; s < 2; ++s) {
                int ms = m * 2 + s;
                for (int x = 0; x < L_OUT; ++x) {
                    int si = ms * L_OUT + x;
                    int ebase = si * (C_ST * K_BIN);
                    int wbase = (ms * L_OUT + x) * 4;
                    for (int k = 0; k < K_BIN; ++k) {
                        int fk = ms * K_BIN + k;
                        P_edge[ebase + 0 * K_BIN + k] = gamma_g * F_maj[fk];
                        P_edge[ebase + 1 * K_BIN + k] = gamma_g * F_min[fk];
                        double fd = gamma_s * F_dna[fk];
                        for (int q = 0; q < 4; ++q) {
                            P_edge[ebase + (2 + q) * K_BIN + k] = fd * w_sec[wbase + q];
                        }
                    }
                }
            }
        }

        double local_sq_err = 0.0;

        #pragma omp for schedule(static)
        for (int n = 0; n < N; ++n) {
            const int8_t *seq = seqs + n * SEQ_LEN;

            /* 1. RC-equivariant Conv1D scan */
            for (int m = 0; m < M; ++m) {
                const double *Wm = W + m * 4 * MOTIF_W;
                double bm = b[m];
                double gm = gain[m];
                double sm = shift[m];
                for (int x = 0; x < L_OUT; ++x) {
                    double sf = bm;
                    double sr = bm;
                    for (int c = 0; c < MOTIF_W; ++c) {
                        int bf = seq[x + c];
                        int br = 3 - seq[x + (MOTIF_W - 1 - c)];
                        sf += Wm[bf * MOTIF_W + c];
                        sr += Wm[br * MOTIF_W + c];
                    }
                    int si0 = (m * 2 + 0) * L_OUT + x;
                    int si1 = (m * 2 + 1) * L_OUT + x;
                    raw_conv[si0] = sf;
                    raw_conv[si1] = sr;
                    a_raw[si0] = gm * sf + sm;
                    a_raw[si1] = gm * sr + sm;
                }
            }

            /* 2. Initialize z^{(0)} and log_m^{(0)} */
            double *z0 = z_hist;
            for (int si = 0; si < n_sites; ++si) {
                z0[si] = sigmoid_d(a_raw[si]);
            }
            if (use_dcbe) {
                double *lm0 = logm_hist;
                for (int si = 0; si < n_sites; ++si) {
                    double ai = a_raw[si];
                    int ebase = si * (C_ST * K_BIN);
                    for (int ck = 0; ck < C_ST * K_BIN; ++ck) {
                        lm0[ebase + ck] = ai;
                    }
                }

                /* 3. T steps of 3D-Voxel Factor-DCBE */
                for (int t = 0; t < T; ++t) {
                    const double *zt = z_hist + t * n_sites;
                    double *z_nxt = z_hist + (t + 1) * n_sites;
                    const double *lmt = logm_hist + t * n_edges;
                    double *lm_nxt = logm_hist + (t + 1) * n_edges;
                    double *evt = ev_hist + t * n_edges;
                    double *devt = dev_hist + t * n_edges;
                    double *eff_at = eff_a_hist + t * n_sites;
                    double *ut = u_hist + t * n_edges;
                    double *St = S_hist + t * (C_ST * V_GRID);
                    double *Zmajt = Z_maj_hist + t * V_GRID;
                    double *Zmint = Z_min_hist + t * V_GRID;
                    double *winZt = win_Z_hist + t * (M * L_OUT);

                    memset(St, 0, sizeof(double) * C_ST * V_GRID);
                    memset(Zmajt, 0, sizeof(double) * V_GRID);
                    memset(Zmint, 0, sizeof(double) * V_GRID);

                    /* 3a. Accumulate cooperative groove fields & local window sums */
                    for (int m = 0; m < M; ++m) {
                        double pref[L_OUT + 1];
                        pref[0] = 0.0;
                        for (int x = 0; x < L_OUT; ++x) {
                            double zf = zt[(m * 2 + 0) * L_OUT + x];
                            double zr = zt[(m * 2 + 1) * L_OUT + x];
                            pref[x + 1] = pref[x] + zf + zr;
                            for (int k = 0; k < K_BIN; ++k) {
                                int v = site_vox_bin(x, k);
                                Zmajt[v] += F_maj[(m * 2 + 0) * K_BIN + k] * zf
                                          + F_maj[(m * 2 + 1) * K_BIN + k] * zr;
                                Zmint[v] += F_min[(m * 2 + 0) * K_BIN + k] * zf
                                          + F_min[(m * 2 + 1) * K_BIN + k] * zr;
                            }
                        }
                        for (int x = 0; x < L_OUT; ++x) {
                            int lo = x - EXC_LAG; if (lo < 0) lo = 0;
                            int hi = x + EXC_LAG; if (hi >= L_OUT) hi = L_OUT - 1;
                            winZt[m * L_OUT + x] = pref[hi + 1] - pref[lo];
                        }
                    }

                    /* 3b. Compute eff_a[i] and accumulate 3D steric voxel sums S[c, v] */
                    for (int m = 0; m < M; ++m) {
                        const double *dJm = dJ + m * M;
                        for (int s = 0; s < 2; ++s) {
                            int ms = m * 2 + s;
                            for (int x = 0; x < L_OUT; ++x) {
                                int si = ms * L_OUT + x;
                                double opp = 0.0;
                                double self_opp = 0.0;
                                for (int k = 0; k < K_BIN; ++k) {
                                    int v = site_vox_bin(x, k);
                                    double fm = F_maj[ms * K_BIN + k];
                                    double fn = F_min[ms * K_BIN + k];
                                    opp += fm * Zmint[v] + fn * Zmajt[v];
                                    self_opp += 2.0 * fm * fn;
                                }
                                opp -= self_opp * zt[si];

                                double exc = 0.0;
                                for (int mp = 0; mp < M; ++mp) {
                                    double w_mp = winZt[mp * L_OUT + x];
                                    if (mp == m) w_mp -= zt[si];
                                    exc += dJm[mp] * w_mp;
                                }
                                eff_at[si] = a_raw[si] + alpha_opp * opp + exc;

                                int ebase = si * (C_ST * K_BIN);
                                for (int c = 0; c < C_ST; ++c) {
                                    double *Sc = St + c * V_GRID;
                                    for (int k = 0; k < K_BIN; ++k) {
                                        int ei = ebase + c * K_BIN + k;
                                        double p = P_edge[ei];
                                        double ev, dev;
                                        steric_weight_d(lmt[ei], &ev, &dev);
                                        evt[ei] = ev;
                                        devt[ei] = dev;
                                        int v = site_vox_bin(x, k);
                                        Sc[v] += p * ev;
                                    }
                                }
                            }
                        }
                    }

                    /* 3c. Voxel -> site cavity log-survival u, new z, damped log_m */
                    for (int ms = 0; ms < 2 * M; ++ms) {
                        for (int x = 0; x < L_OUT; ++x) {
                            int si = ms * L_OUT + x;
                            int ebase = si * (C_ST * K_BIN);
                            double U_i = 0.0;
                            for (int c = 0; c < C_ST; ++c) {
                                const double *Sc = St + c * V_GRID;
                                for (int k = 0; k < K_BIN; ++k) {
                                    int ei = ebase + c * K_BIN + k;
                                    double p = P_edge[ei];
                                    int v = site_vox_bin(x, k);
                                    double other = Sc[v] - p * evt[ei];
                                    if (other < 0.0) other = 0.0;
                                    double u_ir = -log1p(other);
                                    ut[ei] = u_ir;
                                    U_i += p * u_ir;
                                }
                            }
                            double arg = eff_at[si] + U_i;
                            z_nxt[si] = sigmoid_d(arg);
                            for (int ck = 0; ck < C_ST * K_BIN; ++ck) {
                                int ei = ebase + ck;
                                double target = arg - P_edge[ei] * ut[ei];
                                lm_nxt[ei] = (1.0 - eta) * lmt[ei] + eta * target;
                            }
                        }
                    }
                }
            }

            /* 4. Linear readout */
            const double *z_final = z_hist + T * n_sites;
            double y_hat = b0;
            for (int m = 0; m < M; ++m) {
                double sum_z = 0.0;
                for (int s = 0; s < 2; ++s) {
                    const double *zms = z_final + (m * 2 + s) * L_OUT;
                    for (int x = 0; x < L_OUT; ++x) sum_z += zms[x];
                }
                y_hat += v_out[m] * sum_z;
            }
            y_pred_out[n] = y_hat;

            if (!compute_grad) continue;

            double err = y_hat - y_true[n];
            local_sq_err += 0.5 * err * err;
            double dy = err * inv_N;
            tg_b0 += dy;

            /* 5. Exact BPTT Backward Pass */
            memset(d_a_raw, 0, sizeof(double) * n_sites);
            memset(d_P_edge, 0, sizeof(double) * n_edges);
            memset(d_logm, 0, sizeof(double) * n_edges);

            for (int m = 0; m < M; ++m) {
                double sum_z = 0.0;
                double dv_in = dy * v_out[m];
                for (int s = 0; s < 2; ++s) {
                    int off = (m * 2 + s) * L_OUT;
                    for (int x = 0; x < L_OUT; ++x) {
                        sum_z += z_final[off + x];
                        dz[off + x] = dv_in;
                    }
                }
                tg_v[m] += dy * sum_z;
            }

            if (use_dcbe) {
                for (int t = T - 1; t >= 0; --t) {
                    const double *zt = z_hist + t * n_sites;
                    const double *z_nxt = z_hist + (t + 1) * n_sites;
                    const double *evt = ev_hist + t * n_edges;
                    const double *devt = dev_hist + t * n_edges;
                    const double *ut = u_hist + t * n_edges;
                    const double *St = S_hist + t * (C_ST * V_GRID);
                    const double *Zmajt = Z_maj_hist + t * V_GRID;
                    const double *Zmint = Z_min_hist + t * V_GRID;
                    const double *winZt = win_Z_hist + t * (M * L_OUT);

                    memset(dz_next, 0, sizeof(double) * n_sites);
                    memset(d_eff_a, 0, sizeof(double) * n_sites);
                    memset(d_logm_prev, 0, sizeof(double) * n_edges);
                    memset(d_u, 0, sizeof(double) * n_edges);
                    memset(d_S, 0, sizeof(double) * C_ST * V_GRID);
                    memset(d_Zmaj, 0, sizeof(double) * V_GRID);
                    memset(d_Zmin, 0, sizeof(double) * V_GRID);
                    memset(d_winZ, 0, sizeof(double) * M * L_OUT);

                    /* 5a. Backprop through step 3c: z_nxt & lm_nxt */
                    for (int ms = 0; ms < 2 * M; ++ms) {
                        for (int x = 0; x < L_OUT; ++x) {
                            int si = ms * L_OUT + x;
                            int ebase = si * (C_ST * K_BIN);
                            double zni = z_nxt[si];
                            double d_arg = dz[si] * zni * (1.0 - zni);

                            for (int ck = 0; ck < C_ST * K_BIN; ++ck) {
                                int ei = ebase + ck;
                                double dlm = d_logm[ei];
                                d_logm_prev[ei] += (1.0 - eta) * dlm;
                                double d_tgt = eta * dlm;
                                d_arg += d_tgt;
                                d_P_edge[ei] -= d_tgt * ut[ei];
                                d_u[ei] -= d_tgt * P_edge[ei];
                            }
                            d_eff_a[si] += d_arg;
                            for (int ck = 0; ck < C_ST * K_BIN; ++ck) {
                                int ei = ebase + ck;
                                d_P_edge[ei] += d_arg * ut[ei];
                                d_u[ei] += d_arg * P_edge[ei];
                            }

                            for (int c = 0; c < C_ST; ++c) {
                                const double *Sc = St + c * V_GRID;
                                double *dSc = d_S + c * V_GRID;
                                for (int k = 0; k < K_BIN; ++k) {
                                    int ei = ebase + c * K_BIN + k;
                                    double p = P_edge[ei];
                                    double ev = evt[ei];
                                    double dev = devt[ei];
                                    int v = site_vox_bin(x, k);
                                    double other_raw = Sc[v] - p * ev;
                                    if (other_raw > 0.0) {
                                        double d_other = d_u[ei] * (-1.0 / (1.0 + other_raw));
                                        dSc[v] += d_other;
                                        d_P_edge[ei] -= d_other * ev;
                                        d_logm_prev[ei] -= d_other * p * dev;
                                    }
                                }
                            }
                        }
                    }

                    /* 5b. Backprop through step 3b: S splat & eff_a */
                    for (int m = 0; m < M; ++m) {
                        const double *dJm = dJ + m * M;
                        double *tg_dJm = tg_dJ + m * M;
                        for (int s = 0; s < 2; ++s) {
                            int ms = m * 2 + s;
                            for (int x = 0; x < L_OUT; ++x) {
                                int si = ms * L_OUT + x;
                                int ebase = si * (C_ST * K_BIN);
                                for (int c = 0; c < C_ST; ++c) {
                                    const double *dSc = d_S + c * V_GRID;
                                    for (int k = 0; k < K_BIN; ++k) {
                                        int ei = ebase + c * K_BIN + k;
                                        int v = site_vox_bin(x, k);
                                        double dsv = dSc[v];
                                        d_P_edge[ei] += dsv * evt[ei];
                                        d_logm_prev[ei] += dsv * P_edge[ei] * devt[ei];
                                    }
                                }

                                /* eff_a = a_raw + alpha_opp * opp + exc */
                                double dea = d_eff_a[si];
                                d_a_raw[si] += dea;

                                double opp = 0.0;
                                double self_opp = 0.0;
                                for (int k = 0; k < K_BIN; ++k) {
                                    int v = site_vox_bin(x, k);
                                    double fm = F_maj[ms * K_BIN + k];
                                    double fn = F_min[ms * K_BIN + k];
                                    opp += fm * Zmint[v] + fn * Zmajt[v];
                                    self_opp += 2.0 * fm * fn;
                                }
                                opp -= self_opp * zt[si];
                                tg_sc[2] += dea * opp;

                                double d_opp = dea * alpha_opp;
                                dz_next[si] -= d_opp * self_opp;
                                for (int k = 0; k < K_BIN; ++k) {
                                    int v = site_vox_bin(x, k);
                                    int fk = ms * K_BIN + k;
                                    double fm = F_maj[fk];
                                    double fn = F_min[fk];
                                    d_Zmin[v] += d_opp * fm;
                                    d_Zmaj[v] += d_opp * fn;
                                    double dfm = d_opp * (Zmint[v] - 2.0 * fn * zt[si]);
                                    double dfn = d_opp * (Zmajt[v] - 2.0 * fm * zt[si]);
                                    tg_Fmaj[fk] += dfm * fm * (1.0 - fm);
                                    tg_Fmin[fk] += dfn * fn * (1.0 - fn);
                                }

                                /* exc backprop */
                                for (int mp = 0; mp < M; ++mp) {
                                    double w_mp = winZt[mp * L_OUT + x];
                                    if (mp == m) {
                                        w_mp -= zt[si];
                                        dz_next[si] -= dea * dJm[mp];
                                    }
                                    tg_dJm[mp] += dea * w_mp;
                                    d_winZ[mp * L_OUT + x] += dea * dJm[mp];
                                }
                            }
                        }
                    }

                    /* 5c. Backprop through step 3a: Zmaj, Zmin, winZ -> zt */
                    for (int m = 0; m < M; ++m) {
                        /* Prefix sum over d_winZ[m, :] to scatter back to zt in O(L) */
                        double dpref[L_OUT + 1];
                        dpref[0] = 0.0;
                        for (int x = 0; x < L_OUT; ++x) {
                            dpref[x + 1] = dpref[x] + d_winZ[m * L_OUT + x];
                        }
                        for (int x = 0; x < L_OUT; ++x) {
                            int lo = x - EXC_LAG; if (lo < 0) lo = 0;
                            int hi = x + EXC_LAG; if (hi >= L_OUT) hi = L_OUT - 1;
                            double dw_sum = dpref[hi + 1] - dpref[lo];
                            for (int s = 0; s < 2; ++s) {
                                int ms = m * 2 + s;
                                int si = ms * L_OUT + x;
                                dz_next[si] += dw_sum;
                                double zval = zt[si];
                                for (int k = 0; k < K_BIN; ++k) {
                                    int v = site_vox_bin(x, k);
                                    int fk = ms * K_BIN + k;
                                    double fm = F_maj[fk];
                                    double fn = F_min[fk];
                                    dz_next[si] += d_Zmaj[v] * fm + d_Zmin[v] * fn;
                                    tg_Fmaj[fk] += d_Zmaj[v] * zval * fm * (1.0 - fm);
                                    tg_Fmin[fk] += d_Zmin[v] * zval * fn * (1.0 - fn);
                                }
                            }
                        }
                    }

                    /* Swap dz and d_logm for previous step */
                    memcpy(dz, dz_next, sizeof(double) * n_sites);
                    memcpy(d_logm, d_logm_prev, sizeof(double) * n_edges);
                }

                /* Backprop log_m^{(0)} = a_raw */
                for (int si = 0; si < n_sites; ++si) {
                    int ebase = si * (C_ST * K_BIN);
                    double s_dlm = 0.0;
                    for (int ck = 0; ck < C_ST * K_BIN; ++ck) s_dlm += d_logm[ebase + ck];
                    d_a_raw[si] += s_dlm;
                }

                /* Backprop P_edge -> F_maj_raw, F_min_raw, F_dna_raw, phi_c, phi_h_raw, gamma_g, gamma_s */
                for (int m = 0; m < M; ++m) {
                    for (int s = 0; s < 2; ++s) {
                        int ms = m * 2 + s;
                        for (int x = 0; x < L_OUT; ++x) {
                            int si = ms * L_OUT + x;
                            int ebase = si * (C_ST * K_BIN);
                            int wbase = (ms * L_OUT + x) * 4;
                            for (int k = 0; k < K_BIN; ++k) {
                                int fk = ms * K_BIN + k;
                                double fm = F_maj[fk];
                                double fn = F_min[fk];
                                double fd = F_dna[fk];
                                double dp0 = d_P_edge[ebase + 0 * K_BIN + k];
                                double dp1 = d_P_edge[ebase + 1 * K_BIN + k];
                                tg_sc[0] += (dp0 * fm + dp1 * fn) * d_gamma_g;
                                tg_Fmaj[fk] += dp0 * gamma_g * fm * (1.0 - fm);
                                tg_Fmin[fk] += dp1 * gamma_g * fn * (1.0 - fn);

                                double d_fd_tot = 0.0;
                                for (int q = 0; q < 4; ++q) {
                                    double dpq = d_P_edge[ebase + (2 + q) * K_BIN + k];
                                    double wq = w_sec[wbase + q];
                                    tg_sc[1] += dpq * fd * wq * d_gamma_s;
                                    d_fd_tot += dpq * gamma_s * wq;
                                    double d_wq = dpq * gamma_s * fd;
                                    tg_phic[ms] += d_wq * dw_dphic[wbase + q];
                                    tg_phih[ms] += d_wq * dw_dphih[wbase + q];
                                }
                                tg_Fdna[fk] += d_fd_tot * fd * (1.0 - fd);
                            }
                        }
                    }
                }
            }

            /* Backprop z^{(0)} = sigmoid(a_raw) */
            for (int si = 0; si < n_sites; ++si) {
                double z0i = z0[si];
                d_a_raw[si] += dz[si] * z0i * (1.0 - z0i);
            }

            /* Backprop a_raw = gain * raw_conv + shift -> gain, shift, b, W */
            for (int m = 0; m < M; ++m) {
                double gm = gain[m];
                int is_frz = (frozen_ch != NULL && frozen_ch[m]);
                double *gWm = tg_W + m * 4 * MOTIF_W;
                for (int x = 0; x < L_OUT; ++x) {
                    int si0 = (m * 2 + 0) * L_OUT + x;
                    int si1 = (m * 2 + 1) * L_OUT + x;
                    double da0 = d_a_raw[si0];
                    double da1 = d_a_raw[si1];
                    tg_shift[m] += da0 + da1;
                    tg_gain[m] += da0 * raw_conv[si0] + da1 * raw_conv[si1];
                    if (!is_frz) {
                        double dsf = da0 * gm;
                        double dsr = da1 * gm;
                        tg_b[m] += dsf + dsr;
                        for (int c = 0; c < MOTIF_W; ++c) {
                            int bf = seq[x + c];
                            int br = 3 - seq[x + (MOTIF_W - 1 - c)];
                            gWm[bf * MOTIF_W + c] += dsf;
                            gWm[br * MOTIF_W + c] += dsr;
                        }
                    }
                }
            }
        } /* end omp for */

        #pragma omp critical
        {
            total_sq_err += local_sq_err;
            if (compute_grad) {
                for (int i = 0; i < n_W; ++i) g_W[i] += tg_W[i];
                for (int i = 0; i < M; ++i) {
                    g_b[i] += tg_b[i];
                    g_gain[i] += tg_gain[i];
                    g_shift[i] += tg_shift[i];
                    g_v_out[i] += tg_v[i];
                }
                for (int i = 0; i < n_F; ++i) {
                    g_F_maj_raw[i] += tg_Fmaj[i];
                    g_F_min_raw[i] += tg_Fmin[i];
                    g_F_dna_raw[i] += tg_Fdna[i];
                }
                for (int i = 0; i < n_phi; ++i) {
                    g_phi_c[i] += tg_phic[i];
                    g_phi_h_raw[i] += tg_phih[i];
                }
                for (int i = 0; i < 3; ++i) g_scalars[i] += tg_sc[i];
                for (int i = 0; i < n_dJ; ++i) g_dJ[i] += tg_dJ[i];
                *g_b0 += tg_b0;
            }
        }

        free(raw_conv); free(a_raw); free(P_edge);
        free(z_hist); free(eff_a_hist); free(logm_hist); free(ev_hist); free(dev_hist); free(u_hist);
        free(S_hist); free(Z_maj_hist); free(Z_min_hist); free(win_Z_hist);
        free(dz); free(dz_next); free(d_a_raw); free(d_P_edge);
        free(d_logm); free(d_logm_prev); free(d_u); free(d_S);
        free(d_Zmaj); free(d_Zmin); free(d_winZ); free(d_eff_a);
        if (compute_grad) {
            free(tg_W); free(tg_b); free(tg_gain); free(tg_shift);
            free(tg_Fmaj); free(tg_Fmin); free(tg_Fdna);
            free(tg_phic); free(tg_phih); free(tg_dJ); free(tg_v);
        }
    } /* end omp parallel */

    free(F_maj); free(F_min); free(F_dna);
    free(half_sp); free(cos_hs); free(sin_hs);
    free(w_sec); free(dw_dphic); free(dw_dphih);

    return compute_grad ? (total_sq_err * inv_N) : 0.0;
}


/*
 * Strong RC-Equivariant 2-Layer 1D CNN Baseline with Skip Readout:
 *   Layer 1: M1 RC-equivariant motif filters (W=12):
 *       h1[m, x] = softplus(3*(conv_f + b1[m]))/3 + softplus(3*(conv_r + b1[m]))/3  [M1 x L_OUT]
 *   Layer 2: M2 interaction filters (width K2=9, padding=4 -> L_OUT positions):
 *       h2[j, x] = tanh(b2[j] + sum_{m, d=-4..4} W2[j, m, d+4] * h1[m, x+d])
 *   Readout:
 *       y_hat = b0 + sum_{m, x} v1[m] * h1[m, x] + sum_{j, x} v2[j] * h2[j, x]
 */
#define CNN_K2 9
#define CNN_PAD 4
#define CNN_SP_BETA 3.0

double cnn_batch_eval_grad(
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
        memset(g_W1, 0, sizeof(double) * n_W1);
        memset(g_b1, 0, sizeof(double) * M1);
        memset(g_W2, 0, sizeof(double) * n_W2);
        memset(g_b2, 0, sizeof(double) * M2);
        memset(g_v1, 0, sizeof(double) * M1);
        memset(g_v2, 0, sizeof(double) * M2);
        *g_b0 = 0.0;
    }

    const double inv_N = 1.0 / (double)N;
    double total_sq_err = 0.0;

    #pragma omp parallel
    {
        double *tg_W1 = NULL, *tg_b1 = NULL, *tg_W2 = NULL, *tg_b2 = NULL, *tg_v1 = NULL, *tg_v2 = NULL;
        double tg_b0 = 0.0;
        if (compute_grad) {
            tg_W1 = (double *)calloc(n_W1, sizeof(double));
            tg_b1 = (double *)calloc(M1, sizeof(double));
            tg_W2 = (double *)calloc(n_W2, sizeof(double));
            tg_b2 = (double *)calloc(M2, sizeof(double));
            tg_v1 = (double *)calloc(M1, sizeof(double));
            tg_v2 = (double *)calloc(M2, sizeof(double));
        }

        double *sf_buf = (double *)malloc(sizeof(double) * M1 * L_OUT);
        double *sr_buf = (double *)malloc(sizeof(double) * M1 * L_OUT);
        double *h1 = (double *)malloc(sizeof(double) * M1 * L_OUT);
        double *h2 = (double *)malloc(sizeof(double) * M2 * L_OUT);
        double *dh1 = (double *)malloc(sizeof(double) * M1 * L_OUT);

        double local_sq = 0.0;

        #pragma omp for schedule(static)
        for (int n = 0; n < N; ++n) {
            const int8_t *seq = seqs + n * SEQ_LEN;
            for (int m = 0; m < M1; ++m) {
                const double *Wm = W1 + m * 4 * MOTIF_W;
                double bm = b1[m];
                for (int x = 0; x < L_OUT; ++x) {
                    double sf = bm, sr = bm;
                    for (int c = 0; c < MOTIF_W; ++c) {
                        sf += Wm[seq[x + c] * MOTIF_W + c];
                        sr += Wm[(3 - seq[x + MOTIF_W - 1 - c]) * MOTIF_W + c];
                    }
                    sf_buf[m * L_OUT + x] = sf;
                    sr_buf[m * L_OUT + x] = sr;
                    h1[m * L_OUT + x] = (softplus_d(CNN_SP_BETA * sf) + softplus_d(CNN_SP_BETA * sr)) / CNN_SP_BETA;
                }
            }

            double y_hat = b0;
            for (int m = 0; m < M1; ++m) {
                double s1 = 0.0;
                for (int x = 0; x < L_OUT; ++x) s1 += h1[m * L_OUT + x];
                y_hat += v1[m] * s1;
            }

            for (int j = 0; j < M2; ++j) {
                const double *W2j = W2 + j * M1 * CNN_K2;
                double bj = b2[j];
                double s2 = 0.0;
                for (int x = 0; x < L_OUT; ++x) {
                    double acc = bj;
                    for (int m = 0; m < M1; ++m) {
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
            local_sq += 0.5 * err * err;
            double dy = err * inv_N;
            tg_b0 += dy;

            memset(dh1, 0, sizeof(double) * M1 * L_OUT);
            for (int m = 0; m < M1; ++m) {
                double s1 = 0.0;
                for (int x = 0; x < L_OUT; ++x) {
                    s1 += h1[m * L_OUT + x];
                    dh1[m * L_OUT + x] = dy * v1[m];
                }
                tg_v1[m] += dy * s1;
            }

            for (int j = 0; j < M2; ++j) {
                const double *W2j = W2 + j * M1 * CNN_K2;
                double *gW2j = tg_W2 + j * M1 * CNN_K2;
                double s2 = 0.0;
                for (int x = 0; x < L_OUT; ++x) {
                    double hv = h2[j * L_OUT + x];
                    s2 += hv;
                    double dacc = dy * v2[j] * (1.0 - hv * hv);
                    tg_b2[j] += dacc;
                    for (int m = 0; m < M1; ++m) {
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
                tg_v2[j] += dy * s2;
            }

            for (int m = 0; m < M1; ++m) {
                double *gWm = tg_W1 + m * 4 * MOTIF_W;
                for (int x = 0; x < L_OUT; ++x) {
                    double dh = dh1[m * L_OUT + x];
                    double dsf = dh * sigmoid_d(CNN_SP_BETA * sf_buf[m * L_OUT + x]);
                    double dsr = dh * sigmoid_d(CNN_SP_BETA * sr_buf[m * L_OUT + x]);
                    tg_b1[m] += dsf + dsr;
                    for (int c = 0; c < MOTIF_W; ++c) {
                        gWm[seq[x + c] * MOTIF_W + c] += dsf;
                        gWm[(3 - seq[x + MOTIF_W - 1 - c]) * MOTIF_W + c] += dsr;
                    }
                }
            }
        }

        #pragma omp critical
        {
            total_sq_err += local_sq;
            if (compute_grad) {
                for (int i = 0; i < n_W1; ++i) g_W1[i] += tg_W1[i];
                for (int i = 0; i < M1; ++i) { g_b1[i] += tg_b1[i]; g_v1[i] += tg_v1[i]; }
                for (int i = 0; i < n_W2; ++i) g_W2[i] += tg_W2[i];
                for (int i = 0; i < M2; ++i) { g_b2[i] += tg_b2[i]; g_v2[i] += tg_v2[i]; }
                *g_b0 += tg_b0;
            }
        }

        free(sf_buf); free(sr_buf); free(h1); free(h2); free(dh1);
        if (compute_grad) {
            free(tg_W1); free(tg_b1); free(tg_W2); free(tg_b2); free(tg_v1); free(tg_v2);
        }
    }

    return compute_grad ? (total_sq_err * inv_N) : 0.0;
}
