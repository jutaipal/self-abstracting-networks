/* Feature-major, single-threaded FPG1 execution for validated plans.
 * Matching literal and compressed paths. Compile with -ffp-contract=off
 * to compare replay with the NumPy/SciPy float32 interpreter. */
#include <stddef.h>
#include <stdint.h>

int run_layer(float *restrict bank, float *restrict output, const float *bias,
              const int32_t *body, const float *slope,
              const int32_t *offset, const int32_t *index, const float *value,
              int d, int k, int h, int n, int count, int relu) {
    if (d<1 || k<0 || h<1 || n<1 || count<0 || offset[0]!=0 || offset[h]!=count) return 1;
    for (int i=0; i<k; i++) {
        int a=body[3*i], b=body[3*i+1], kind=body[3*i+2];
        if (a<0 || a>=d || b<0 || b>=d || a==b || kind<0 || kind>3) return 2;
        const float *x=bank+(size_t)n*a, *y=bank+(size_t)n*b;
        float *z=bank+(size_t)n*(d+i);
        if (kind==0) {
            for (int t=0; t<n; t++) z[t]=x[t]+y[t];
        } else if (kind==1) {
            for (int t=0; t<n; t++) z[t]=x[t]-y[t];
        } else {
            const float m=slope[i];
            for (int t=0; t<n; t++) z[t]=x[t]+m*y[t];
        }
    }
    for (int j=0; j<h; j++) {
        int lo=offset[j], hi=offset[j+1];
        if (lo<0 || hi<lo || hi>count) return 3;
        float *dest=output+(size_t)n*j;
        for (int t=0; t<n; t++) dest[t]=0;
        for (int m=lo; m<hi; m++) {
            if (index[m]<0 || index[m]>=d+k) return 4;
            const float *x=bank+(size_t)n*index[m];
            const float w=value[m];
            for (int t=0; t<n; t++) dest[t]+=w*x[t];
        }
        for (int t=0; t<n; t++) {
            float v=dest[t]+bias[j];
            dest[t]=relu && v<0.f ? 0.f : v;
        }
    }
    return 0;
}
