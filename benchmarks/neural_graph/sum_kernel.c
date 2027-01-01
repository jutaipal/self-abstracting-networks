/* Matched signed sparse and shared graph kernel. Input is features x batch.
 * The Python harness validates the graph and bounds all int64 sums first. */
#include <stdint.h>
#include <stddef.h>

int run_layer(int64_t *restrict bank, int64_t *restrict dst,
              const int16_t *restrict terms, const int32_t *restrict bias,
              int d, int k, int h, int n, int length, int relu) {
    if (d < 1 || k < 0 || h < 1 || n < 1 || length < 2*k) return 1;
    int pos = 0;
    for (int i = d; i < d+k; i++) {
        int a = terms[pos++], b = terms[pos++];
        int absb = b < 0 ? -b : b;
        if (a < 1 || a >= absb || absb > i) return 2;
        const int64_t *x = bank + (size_t)(a-1)*n;
        const int64_t *y = bank + (size_t)(absb-1)*n;
        int64_t *z = bank + (size_t)i*n;
        if (b > 0) for (int t=0; t<n; t++) z[t] = x[t] + y[t];
        else       for (int t=0; t<n; t++) z[t] = x[t] - y[t];
    }
    for (int j = 0; j < h; j++) {
        int64_t *z = dst + (size_t)j*n;
        for (int t=0; t<n; t++) z[t] = bias[j];
        if (pos >= length) return 3;
        int count = terms[pos++];
        if (count < 0 || count > length-pos) return 4;
        for (int a = 0; a < count; a++) {
            int ref = terms[pos++], id = ref < 0 ? -ref : ref;
            if (id < 1 || id > d+k) return 5;
            const int64_t *x = bank + (size_t)(id-1)*n;
            if (ref > 0) for (int t=0; t<n; t++) z[t] += x[t];
            else         for (int t=0; t<n; t++) z[t] -= x[t];
        }
        if (relu) for (int t=0; t<n; t++) if (z[t]<0) z[t] = 0;
    }
    return pos == length ? 0 : 6;
}
