/* Two deterministic 2-opt sweeps on a closed tour. The caller supplies
   a symmetric matrix and a permutation, initially a preorder of the MST.
   This improves or preserves the metric double-tree bound. */
#include <stddef.h>
static inline double edge(const double *d, int n, int i, int j) {
    return d[(size_t)i * n + j];
}
void shorten(const double *d, int n, int *p) {
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < n - 2; ++i) {
            for (int j = i + 2; j < n; ++j) {
                if (i == 0 && j == n-1) continue;
                int a=p[i], b=p[i+1], c=p[j], e=p[(j+1)%n];
                double old = edge(d,n,a,b) + edge(d,n,c,e);
                double alt = edge(d,n,a,c) + edge(d,n,b,e);
                if (alt + 1e-13 < old) {
                    for (int l=i+1, r=j; l<r; ++l, --r) {
                        int t=p[l]; p[l]=p[r]; p[r]=t;
                    }
                }
            }
        }
    }
}
