/* Exact rANS for the eleven high bits of each float. 18-bit frequency grid. */
#include <stddef.h>
#include <stdint.h>
size_t pack(const uint32_t *base, const uint32_t *freq, size_t n, uint8_t *dst) {
    uint32_t s = 1u << 23;
    const size_t capacity = 3*n + 4;
    size_t end = capacity;
    while(n) {
        --n;
        uint32_t f = freq[n];
        if(!f || f > (1u<<18) || base[n] > (1u<<18)-f) return 0;
        while(s >= 8192u*f) {
            dst[--end] = (uint8_t)s;
            s >>= 8;
        }
        s = ((s/f)<<18)+(s%f)+base[n];
    }
    for(int j=3;j>=0;--j) dst[--end] = (uint8_t)(s>>(8*j));
    return capacity-end;
}
