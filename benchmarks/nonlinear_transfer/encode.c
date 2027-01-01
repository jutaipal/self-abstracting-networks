/* Binary rANS encoder. State and normalization agree with switch_reader.py.
   Each bit has nonzero probability, hence at most one byte per symbol. */
#include <stdint.h>
#include <stddef.h>
size_t put(const uint8_t *bit, const uint8_t *prob, size_t n, uint8_t *out) {
    const uint32_t L = 1u<<23;
    uint32_t state = L;
    size_t end = n+4;
    while (n) {
        --n;
        const uint32_t f = bit[n] ? prob[n] : 256u-prob[n];
        const uint32_t base = bit[n] ? 256u-prob[n] : 0;
        if (!f || f>255) return 0;
        if (state >= f*L) {
            out[--end] = (uint8_t)state;
            state >>= 8;
        }
        state = ((state/f)<<8) + state%f + base;
    }
    for (int j=3;j>=0;--j) out[--end]=(uint8_t)(state>>(8*j));
    return end;
}
