/*
 * Pure C + OpenMP exact O(L) forward-backward DP & reverse-mode adjoint kernels
 * for 1D hard-core TF steric exclusion and Joint TF + Nucleosome steric competition.
 *
 * Compiled on demand with: gcc -O3 -march=native -fopenmp -shared -fPIC
 * Zero external headers (no Python.h required); called via ctypes on contiguous [N, L] buffers.
 */
#include <math.h>
#include <stddef.h>

static inline double logaddexp_f64(double a, double b) {
    double m = a > b ? a : b;
    double d = fabs(a - b);
    return m + log1p(exp(-d));
}

static inline float logaddexp_f32(float a, float b) {
    float m = a > b ? a : b;
    float d = fabsf(a - b);
    return m + log1pf(expf(-d));
}

/* ==================== 1D TF Steric Exclusion (float32) ==================== */
void dp1d_fwd_f32(const float* E, float* alpha, float* beta, int N, int L, int w) {
    int n_starts = L - w + 1;
    int L1 = L + 1;
    #pragma omp parallel for schedule(static) num_threads(8) if (N >= 16)
    for (int n = 0; n < N; ++n) {
        const float* e = E + (size_t)n * n_starts;
        float* a = alpha + (size_t)n * L1;
        float* b = beta + (size_t)n * L1;

        a[0] = 0.0f;
        for (int t = 1; t <= L; ++t) {
            float prev = a[t - 1];
            if (t >= w) {
                a[t] = logaddexp_f32(prev, a[t - w] + e[t - w]);
            } else {
                a[t] = prev;
            }
        }
        b[L] = 0.0f;
        for (int t = L - 1; t >= 0; --t) {
            float nxt = b[t + 1];
            if (t + w <= L) {
                b[t] = logaddexp_f32(nxt, b[t + w] + e[t]);
            } else {
                b[t] = nxt;
            }
        }
    }
}

void dp1d_bwd_f32(const float* E, const float* alpha, const float* beta,
                  float* ga, float* gb, float* gE, int N, int L, int w) {
    int n_starts = L - w + 1;
    int L1 = L + 1;
    #pragma omp parallel for schedule(static) num_threads(8) if (N >= 16)
    for (int n = 0; n < N; ++n) {
        const float* e = E + (size_t)n * n_starts;
        const float* a = alpha + (size_t)n * L1;
        const float* b = beta + (size_t)n * L1;
        float* ga_n = ga + (size_t)n * L1;
        float* gb_n = gb + (size_t)n * L1;
        float* ge_n = gE + (size_t)n * n_starts;

        for (int s = 0; s < n_starts; ++s) ge_n[s] = 0.0f;

        for (int t = L; t >= 1; --t) {
            float gc = ga_n[t];
            if (t >= w) {
                float sig = expf(a[t - w] + e[t - w] - a[t]);
                ga_n[t - 1] += (1.0f - sig) * gc;
                ga_n[t - w] += sig * gc;
                ge_n[t - w] += sig * gc;
            } else {
                ga_n[t - 1] += gc;
            }
        }
        for (int t = 0; t < L; ++t) {
            float gc = gb_n[t];
            if (t + w <= L) {
                float sig = expf(b[t + w] + e[t] - b[t]);
                gb_n[t + 1] += (1.0f - sig) * gc;
                gb_n[t + w] += sig * gc;
                ge_n[t] += sig * gc;
            } else {
                gb_n[t + 1] += gc;
            }
        }
    }
}

/* ==================== 1D TF Steric Exclusion (float64) ==================== */
void dp1d_fwd_f64(const double* E, double* alpha, double* beta, int N, int L, int w) {
    int n_starts = L - w + 1;
    int L1 = L + 1;
    #pragma omp parallel for schedule(static) num_threads(8) if (N >= 16)
    for (int n = 0; n < N; ++n) {
        const double* e = E + (size_t)n * n_starts;
        double* a = alpha + (size_t)n * L1;
        double* b = beta + (size_t)n * L1;

        a[0] = 0.0;
        for (int t = 1; t <= L; ++t) {
            double prev = a[t - 1];
            a[t] = (t >= w) ? logaddexp_f64(prev, a[t - w] + e[t - w]) : prev;
        }
        b[L] = 0.0;
        for (int t = L - 1; t >= 0; --t) {
            double nxt = b[t + 1];
            b[t] = (t + w <= L) ? logaddexp_f64(nxt, b[t + w] + e[t]) : nxt;
        }
    }
}

void dp1d_bwd_f64(const double* E, const double* alpha, const double* beta,
                  double* ga, double* gb, double* gE, int N, int L, int w) {
    int n_starts = L - w + 1;
    int L1 = L + 1;
    #pragma omp parallel for schedule(static) num_threads(8) if (N >= 16)
    for (int n = 0; n < N; ++n) {
        const double* e = E + (size_t)n * n_starts;
        const double* a = alpha + (size_t)n * L1;
        const double* b = beta + (size_t)n * L1;
        double* ga_n = ga + (size_t)n * L1;
        double* gb_n = gb + (size_t)n * L1;
        double* ge_n = gE + (size_t)n * n_starts;

        for (int s = 0; s < n_starts; ++s) ge_n[s] = 0.0;

        for (int t = L; t >= 1; --t) {
            double gc = ga_n[t];
            if (t >= w) {
                double sig = exp(a[t - w] + e[t - w] - a[t]);
                ga_n[t - 1] += (1.0 - sig) * gc;
                ga_n[t - w] += sig * gc;
                ge_n[t - w] += sig * gc;
            } else {
                ga_n[t - 1] += gc;
            }
        }
        for (int t = 0; t < L; ++t) {
            double gc = gb_n[t];
            if (t + w <= L) {
                double sig = exp(b[t + w] + e[t] - b[t]);
                gb_n[t + 1] += (1.0 - sig) * gc;
                gb_n[t + w] += sig * gc;
                ge_n[t] += sig * gc;
            } else {
                gb_n[t + 1] += gc;
            }
        }
    }
}

/* ==================== Joint TF + Nucleosome (float32) ==================== */
void joint_dp_fwd_f32(const float* E_tf, const float* E_nuc, float* alpha, float* beta,
                      int N, int L, int w_tf, int w_nuc) {
    int n_tf = L - w_tf + 1;
    int n_nc = L - w_nuc + 1;
    int L1 = L + 1;
    #pragma omp parallel for schedule(static) num_threads(8) if (N >= 8)
    for (int n = 0; n < N; ++n) {
        const float* et = E_tf + (size_t)n * n_tf;
        const float* en = E_nuc + (size_t)n * n_nc;
        float* a = alpha + (size_t)n * L1;
        float* b = beta + (size_t)n * L1;

        a[0] = 0.0f;
        for (int t = 1; t <= L; ++t) {
            float cur = a[t - 1];
            if (t >= w_tf) cur = logaddexp_f32(cur, a[t - w_tf] + et[t - w_tf]);
            if (t >= w_nuc) cur = logaddexp_f32(cur, a[t - w_nuc] + en[t - w_nuc]);
            a[t] = cur;
        }
        b[L] = 0.0f;
        for (int t = L - 1; t >= 0; --t) {
            float cur = b[t + 1];
            if (t + w_tf <= L) cur = logaddexp_f32(cur, b[t + w_tf] + et[t]);
            if (t + w_nuc <= L) cur = logaddexp_f32(cur, b[t + w_nuc] + en[t]);
            b[t] = cur;
        }
    }
}

void joint_dp_bwd_f32(const float* E_tf, const float* E_nuc, const float* alpha, const float* beta,
                      float* ga, float* gb, float* gE_tf, float* gE_nuc,
                      int N, int L, int w_tf, int w_nuc) {
    int n_tf = L - w_tf + 1;
    int n_nc = L - w_nuc + 1;
    int L1 = L + 1;
    #pragma omp parallel for schedule(static) num_threads(8) if (N >= 8)
    for (int n = 0; n < N; ++n) {
        const float* et = E_tf + (size_t)n * n_tf;
        const float* en = E_nuc + (size_t)n * n_nc;
        const float* a = alpha + (size_t)n * L1;
        const float* b = beta + (size_t)n * L1;
        float* ga_n = ga + (size_t)n * L1;
        float* gb_n = gb + (size_t)n * L1;
        float* get_n = gE_tf + (size_t)n * n_tf;
        float* gen_n = gE_nuc + (size_t)n * n_nc;

        for (int s = 0; s < n_tf; ++s) get_n[s] = 0.0f;
        for (int s = 0; s < n_nc; ++s) gen_n[s] = 0.0f;

        for (int t = L; t >= 1; --t) {
            float gc = ga_n[t];
            float a_t = a[t];
            ga_n[t - 1] += expf(a[t - 1] - a_t) * gc;
            if (t >= w_tf) {
                float p_tf = expf(a[t - w_tf] + et[t - w_tf] - a_t);
                ga_n[t - w_tf] += p_tf * gc;
                get_n[t - w_tf] += p_tf * gc;
            }
            if (t >= w_nuc) {
                float p_nc = expf(a[t - w_nuc] + en[t - w_nuc] - a_t);
                ga_n[t - w_nuc] += p_nc * gc;
                gen_n[t - w_nuc] += p_nc * gc;
            }
        }
        for (int t = 0; t < L; ++t) {
            float gc = gb_n[t];
            float b_t = b[t];
            gb_n[t + 1] += expf(b[t + 1] - b_t) * gc;
            if (t + w_tf <= L) {
                float p_tf = expf(b[t + w_tf] + et[t] - b_t);
                gb_n[t + w_tf] += p_tf * gc;
                get_n[t] += p_tf * gc;
            }
            if (t + w_nuc <= L) {
                float p_nc = expf(b[t + w_nuc] + en[t] - b_t);
                gb_n[t + w_nuc] += p_nc * gc;
                gen_n[t] += p_nc * gc;
            }
        }
    }
}

/* ==================== Joint TF + Nucleosome (float64) ==================== */
void joint_dp_fwd_f64(const double* E_tf, const double* E_nuc, double* alpha, double* beta,
                      int N, int L, int w_tf, int w_nuc) {
    int n_tf = L - w_tf + 1;
    int n_nc = L - w_nuc + 1;
    int L1 = L + 1;
    #pragma omp parallel for schedule(static) num_threads(8) if (N >= 8)
    for (int n = 0; n < N; ++n) {
        const double* et = E_tf + (size_t)n * n_tf;
        const double* en = E_nuc + (size_t)n * n_nc;
        double* a = alpha + (size_t)n * L1;
        double* b = beta + (size_t)n * L1;

        a[0] = 0.0;
        for (int t = 1; t <= L; ++t) {
            double cur = a[t - 1];
            if (t >= w_tf) cur = logaddexp_f64(cur, a[t - w_tf] + et[t - w_tf]);
            if (t >= w_nuc) cur = logaddexp_f64(cur, a[t - w_nuc] + en[t - w_nuc]);
            a[t] = cur;
        }
        b[L] = 0.0;
        for (int t = L - 1; t >= 0; --t) {
            double cur = b[t + 1];
            if (t + w_tf <= L) cur = logaddexp_f64(cur, b[t + w_tf] + et[t]);
            if (t + w_nuc <= L) cur = logaddexp_f64(cur, b[t + w_nuc] + en[t]);
            b[t] = cur;
        }
    }
}

void joint_dp_bwd_f64(const double* E_tf, const double* E_nuc, const double* alpha, const double* beta,
                      double* ga, double* gb, double* gE_tf, double* gE_nuc,
                      int N, int L, int w_tf, int w_nuc) {
    int n_tf = L - w_tf + 1;
    int n_nc = L - w_nuc + 1;
    int L1 = L + 1;
    #pragma omp parallel for schedule(static) num_threads(8) if (N >= 8)
    for (int n = 0; n < N; ++n) {
        const double* et = E_tf + (size_t)n * n_tf;
        const double* en = E_nuc + (size_t)n * n_nc;
        const double* a = alpha + (size_t)n * L1;
        const double* b = beta + (size_t)n * L1;
        double* ga_n = ga + (size_t)n * L1;
        double* gb_n = gb + (size_t)n * L1;
        double* get_n = gE_tf + (size_t)n * n_tf;
        double* gen_n = gE_nuc + (size_t)n * n_nc;

        for (int s = 0; s < n_tf; ++s) get_n[s] = 0.0;
        for (int s = 0; s < n_nc; ++s) gen_n[s] = 0.0;

        for (int t = L; t >= 1; --t) {
            double gc = ga_n[t];
            double a_t = a[t];
            ga_n[t - 1] += exp(a[t - 1] - a_t) * gc;
            if (t >= w_tf) {
                double p_tf = exp(a[t - w_tf] + et[t - w_tf] - a_t);
                ga_n[t - w_tf] += p_tf * gc;
                get_n[t - w_tf] += p_tf * gc;
            }
            if (t >= w_nuc) {
                double p_nc = exp(a[t - w_nuc] + en[t - w_nuc] - a_t);
                ga_n[t - w_nuc] += p_nc * gc;
                gen_n[t - w_nuc] += p_nc * gc;
            }
        }
        for (int t = 0; t < L; ++t) {
            double gc = gb_n[t];
            double b_t = b[t];
            gb_n[t + 1] += exp(b[t + 1] - b_t) * gc;
            if (t + w_tf <= L) {
                double p_tf = exp(b[t + w_tf] + et[t] - b_t);
                gb_n[t + w_tf] += p_tf * gc;
                get_n[t] += p_tf * gc;
            }
            if (t + w_nuc <= L) {
                double p_nc = exp(b[t + w_nuc] + en[t] - b_t);
                gb_n[t + w_nuc] += p_nc * gc;
                gen_n[t] += p_nc * gc;
            }
        }
    }
}
