/* Small integer-code evaluator. Benchmark inputs keep all differences below 2^25. */
#include <stdint.h>
static int gamma_bits(unsigned v) { return 1 + 2 * (31 - __builtin_clz(v)); }

static int cost(const int64_t *x, const int64_t *m, int d) {
    int bits=0, n=0;
    for(int j=0; j<d; j++) {
        int64_t t=x[j]-m[j];
        if (t) {
            ++n;
            bits+=5+gamma_bits((unsigned)(t<0 ? -t : t));
        }
    }
    return bits+gamma_bits(n+1);
}

void score(const int64_t *x, const int64_t *m, const int32_t *ids, int16_t *out,
           int rows, int width, int d, int mode) {
    for(int i=0; i<rows; ++i) {
        const int64_t *a=x+2*d*i;
        for(int j=0; j<width; ++j) {
            int r=i*width+j;
            const int64_t *b=m+2*d*(ids ? ids[r] : j);
            int u=mode==1 ? 32767 : cost(a,b,d);
            int v=mode==0 ? 32767 : cost(a+d,b+d,d);
            out[r]=(u<v ? u : v)+(mode==2);
        }
    }
}
