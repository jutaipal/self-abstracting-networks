/* Fast exact Viterbi + Krichevsky-Trofimov (KT) two-part lossless dictionary coder.
 * Exhaustively evaluates all 2^M dictionaries for a musical token sequence.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline double elias_gamma_bits(int n) {
    if (n <= 1) return 1.0;
    int k = 0;
    int v = n;
    while (v >>= 1) k++;
    return (double)(2 * k + 1);
}

static inline double kt_stream_bits(
    int total_len,
    int alpha_size,
    const int *c_atom, int V,
    const int *c_motif, int M,
    int mask
) {
    static const double LGAMMA_HALF = 0.5723649429247001; /* lgamma(0.5) = log(sqrt(pi)) */
    static const double INV_LN2 = 1.4426950408889634;
    double half_A = 0.5 * (double)alpha_size;
    double nats = lgamma((double)total_len + half_A) - lgamma(half_A);
    for (int a = 0; a < V; a++) {
        if (c_atom[a] > 0) {
            nats -= (lgamma((double)c_atom[a] + 0.5) - LGAMMA_HALF);
        }
    }
    for (int j = 0; j < M; j++) {
        if ((mask & (1 << j)) && c_motif[j] > 0) {
            nats -= (lgamma((double)c_motif[j] + 0.5) - LGAMMA_HALF);
        }
    }
    return nats * INV_LN2;
}

/* Evaluates all 2^M dictionaries for one movement.
 * Outputs model_bits[2^M] and resid_bits[2^M] (exact lossless KT stream bits).
 */
void eval_all_dictionaries(
    const int *seq, int T, int V,
    const double *base_atom_bits,
    const int *motif_lens,
    const int *motif_raw_counts,
    const double *motif_model_bits,
    const uint32_t *match_masks,
    int M,
    double *out_model_bits,
    double *out_resid_bits
) {
    int n_masks = 1 << M;
    double *dp = (double *)malloc((size_t)(T + 1) * sizeof(double));
    int *choice = (int *)malloc((size_t)(T + 1) * sizeof(int)); /* -1 = atom, j >= 0 = motif j */
    int *c_atom = (int *)malloc((size_t)V * sizeof(int));
    int *c_motif = (int *)malloc((size_t)M * sizeof(int));
    double *cur_atom_cost = (double *)malloc((size_t)V * sizeof(double));
    double *cur_motif_cost = (double *)malloc((size_t)M * sizeof(double));
    const double INV_LN2 = 1.4426950408889634;

    for (int mask = 0; mask < n_masks; mask++) {
        int k = __builtin_popcount((unsigned int)mask);
        int A = V + k;
        double m_bits = elias_gamma_bits(k + 1);
        for (int j = 0; j < M; j++) {
            if (mask & (1 << j)) {
                m_bits += motif_model_bits[j];
            }
        }
        out_model_bits[mask] = m_bits;

        if (mask == 0) {
            memset(c_atom, 0, (size_t)V * sizeof(int));
            for (int t = 0; t < T; t++) c_atom[seq[t]]++;
            memset(c_motif, 0, (size_t)M * sizeof(int));
            out_resid_bits[0] = kt_stream_bits(T, V, c_atom, V, c_motif, M, 0);
            continue;
        }

        /* Initialize costs from base unigram + raw motif counts */
        double denom0 = (double)T + 0.5 * (double)A;
        for (int a = 0; a < V; a++) cur_atom_cost[a] = base_atom_bits[a];
        for (int j = 0; j < M; j++) {
            if (mask & (1 << j)) {
                cur_motif_cost[j] = -log(((double)motif_raw_counts[j] + 0.5) / denom0) * INV_LN2;
            }
        }

        double best_r = 1e300;
        /* 3 coordinate-refinement Viterbi passes (monotone exact KT evaluation) */
        for (int it = 0; it < 3; it++) {
            dp[0] = 0.0;
            for (int t = 1; t <= T; t++) dp[t] = 1e300;
            for (int t = 0; t < T; t++) {
                double base_v = dp[t];
                /* Atomic step */
                double v_atom = base_v + cur_atom_cost[seq[t]];
                if (v_atom < dp[t + 1]) {
                    dp[t + 1] = v_atom;
                    choice[t + 1] = -1;
                }
                /* Active motif steps starting at t */
                uint32_t act = match_masks[t] & (uint32_t)mask;
                while (act) {
                    int j = __builtin_ctz(act);
                    act &= (act - 1);
                    int L = motif_lens[j];
                    int nxt = t + L;
                    if (nxt <= T) {
                        double vm = base_v + cur_motif_cost[j];
                        if (vm < dp[nxt]) {
                            dp[nxt] = vm;
                            choice[nxt] = j;
                        }
                    }
                }
            }

            /* Backtrack exact parse & count symbol occurrences */
            memset(c_atom, 0, (size_t)V * sizeof(int));
            memset(c_motif, 0, (size_t)M * sizeof(int));
            int S_len = 0;
            int pos = T;
            while (pos > 0) {
                int ch = choice[pos];
                if (ch < 0) {
                    c_atom[seq[pos - 1]]++;
                    pos -= 1;
                } else {
                    c_motif[ch]++;
                    pos -= motif_lens[ch];
                }
                S_len++;
            }

            double r_bits = kt_stream_bits(S_len, A, c_atom, V, c_motif, M, mask);
            if (r_bits < best_r) {
                best_r = r_bits;
            } else if (it >= 1) {
                break;
            }

            /* Update Viterbi symbol costs from empirical KT probabilities */
            double denom = (double)S_len + 0.5 * (double)A;
            for (int a = 0; a < V; a++) {
                cur_atom_cost[a] = -log(((double)c_atom[a] + 0.5) / denom) * INV_LN2;
            }
            for (int j = 0; j < M; j++) {
                if (mask & (1 << j)) {
                    cur_motif_cost[j] = -log(((double)c_motif[j] + 0.5) / denom) * INV_LN2;
                }
            }
        }
        out_resid_bits[mask] = best_r;
    }

    free(dp);
    free(choice);
    free(c_atom);
    free(c_motif);
    free(cur_atom_cost);
    free(cur_motif_cost);
}
