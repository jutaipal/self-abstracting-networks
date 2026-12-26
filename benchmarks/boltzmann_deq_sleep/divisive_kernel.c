/*
 * divisive_kernel.c — Exact forward & backward C kernel for the damped
 * Divisive Cavity Boltzmann Equilibrium layer:
 *   z_i^{(k+1)} = (1 - eta) * z_i^{(k)}
 *                 + eta * sigmoid(a_i + sum_{j!=i} C_coop[i,j] z_j^{(k)})
 *                       * prod_{j!=i} (1 - C_inh[i,j] z_j^{(k)})
 *
 * Compiled with: gcc -O3 -shared -fPIC divisive_kernel.c -lm -o libdivisive.so
 */

#include <math.h>
#include <string.h>

static inline double fast_sigmoid(double x) {
    if (x >= 0.0) {
        double z = exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        double z = exp(x);
        return z / (1.0 + z);
    }
}

void divisive_forward(
    int M, int steps, double eta,
    const double *a,       /* [M] */
    const double *C_inh,   /* [M * M] */
    const double *C_coop,  /* [M * M] */
    double *z_out          /* [M] */
) {
    double z[64], z_next[64];
    for (int i = 0; i < M; ++i) z[i] = fast_sigmoid(a[i]);
    for (int s = 0; s < steps; ++s) {
        for (int i = 0; i < M; ++i) {
            const double *rc = C_coop + i * M;
            const double *ri = C_inh + i * M;
            double coop = a[i];
            double unb = 1.0;
            for (int j = 0; j < M; ++j) {
                if (i == j) continue;
                double zj = z[j];
                coop += rc[j] * zj;
                unb *= (1.0 - ri[j] * zj);
            }
            double si = fast_sigmoid(coop);
            z_next[i] = (1.0 - eta) * z[i] + eta * (si * unb);
        }
        memcpy(z, z_next, (size_t)M * sizeof(double));
    }
    memcpy(z_out, z, (size_t)M * sizeof(double));
}

double divisive_sample_grad(
    int M, int P, int steps, double eta,
    const double *a,        /* [M] */
    const double *C_inh,    /* [M * M] */
    const double *C_coop,   /* [M * M] */
    const double *alpha,    /* [M / P] */
    double b_out,
    double y_target,
    double scale_m,         /* 1.0 / batch_size */
    double *z_fin_out,      /* [M] */
    double *ga_aff_out,     /* [M] */
    double *g_inh_acc,      /* [M * M], accumulated += */
    double *g_coop_acc      /* [M * M], accumulated += */
) {
    double trace[32][64];
    double sigs[32][64];
    double prods[32][64];

    for (int i = 0; i < M; ++i) trace[0][i] = fast_sigmoid(a[i]);

    for (int s = 0; s < steps; ++s) {
        const double *z = trace[s];
        double *zn = trace[s + 1];
        for (int i = 0; i < M; ++i) {
            const double *rc = C_coop + i * M;
            const double *ri = C_inh + i * M;
            double coop = a[i];
            double unb = 1.0;
            for (int j = 0; j < M; ++j) {
                if (i == j) continue;
                double zj = z[j];
                coop += rc[j] * zj;
                unb *= (1.0 - ri[j] * zj);
            }
            double si = fast_sigmoid(coop);
            sigs[s][i] = si;
            prods[s][i] = unb;
            zn[i] = (1.0 - eta) * z[i] + eta * (si * unb);
        }
    }

    const double *z_fin = trace[steps];
    double pred = b_out;
    for (int i = 0; i < M; ++i) {
        z_fin_out[i] = z_fin[i];
        pred += alpha[i / P] * z_fin[i];
        ga_aff_out[i] = 0.0;
    }

    double err = 2.0 * (pred - y_target) * scale_m;
    double gz[64], gz_prev[64];
    for (int i = 0; i < M; ++i) gz[i] = err * alpha[i / P];

    for (int s = steps - 1; s >= 0; --s) {
        const double *zp = trace[s];
        const double *sv = sigs[s];
        const double *uv = prods[s];
        for (int i = 0; i < M; ++i) gz_prev[i] = (1.0 - eta) * gz[i];

        for (int i = 0; i < M; ++i) {
            double g_tgt = eta * gz[i];
            if (fabs(g_tgt) < 1e-14) continue;
            double si = sv[i];
            double ui = uv[i];
            double g_coop_i = g_tgt * ui * si * (1.0 - si);
            ga_aff_out[i] += g_coop_i;

            const double *rc = C_coop + i * M;
            const double *ri = C_inh + i * M;
            double *gc_row = g_coop_acc + i * M;
            double *gi_row = g_inh_acc + i * M;

            for (int j = 0; j < M; ++j) {
                if (i == j) continue;
                double zj = zp[j];
                gc_row[j] += g_coop_i * zj;
                gz_prev[j] += g_coop_i * rc[j];

                double denom = 1.0 - ri[j] * zj;
                if (denom < 1e-6) denom = 1e-6;
                double g_prod_ij = -g_tgt * si * (ui / denom);
                gi_row[j] += g_prod_ij * zj;
                gz_prev[j] += g_prod_ij * ri[j];
            }
        }
        memcpy(gz, gz_prev, (size_t)M * sizeof(double));
    }

    for (int i = 0; i < M; ++i) {
        double z0i = trace[0][i];
        ga_aff_out[i] += gz[i] * z0i * (1.0 - z0i);
    }

    return err;
}
