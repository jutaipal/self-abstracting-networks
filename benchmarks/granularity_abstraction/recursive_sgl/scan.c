/* Bounded executor for one Boolean field, max 63 nodes, max eight operations.
 * A bit denotes membership in a vertex set. A trial fails on its first
 * counterexample. Cost increments before a graph starts or a round executes.
 */
#include <stdint.h>
#include <math.h>

typedef struct {
    uint64_t initial, mask[3], neighbors[64];
    double weight[64], label;
} Graph;

static int run(const Graph *g, const char *p, int repeat, int *left, double *out) {
    uint64_t h = g->initial;
    int len = 0;
    while(p[len]) ++len;
    for (int round=0; round<64; round++) {
        if (*left < len+1) return 0;
        *left -= len+1;
        uint64_t v = h;
        for(int j=0; j<len; j++) {
            if (p[j]=='n') {
                uint64_t next=0;
                while (v) {
                    next |= g->neighbors[__builtin_ctzll(v)];
                    v &= v-1;
                }
                v = next;
            } else {
                v &= g->mask[p[j]-'a'];
            }
        }
        uint64_t newh = h|v;
        if (!repeat || newh == h) {
            if (*left < 2) return 0;
            *left -= 2;
            double total=0;
            while (newh) {
                total += g->weight[__builtin_ctzll(newh)];
                newh &= newh-1;
            }
            *out = total;
            return 1;
        }
        h = newh;
    }
    return -1;
}

/* Each record contains a mode byte then a null-terminated string of atoms.
 * Return the first accepted index, -1 if exhausted, -2 on iteration failure.
 * stats = remaining, attempted, graph calls, rollbacks after provisional fit.
 */
int scan(const Graph *g, int ng, const unsigned char *codes, int size, int start,
         int split, int *stats) {
    for (int i=start; i<size; i++) {
        const unsigned char *p=codes+10*i;
        if (stats[0] == 0) return -1;
        stats[1]++;
        int j=0;
        for (;j<ng;j++) {
            double y;
            int ok=run(&g[j], (const char *)(p+1), p[0], &stats[0], &y);
            if (ok<0) return -2;
            if (!ok) return -1;
            stats[2]++;
            if (fabs(y-g[j].label)>1e-8) {
                if(j>=split) stats[3]++;
                break;
            }
        }
        if (j==ng) return i;
    }
    return -1;
}

int predict(const Graph *g, int ng, const char *p, int repeat, double *out) {
    int budget=1000000000;
    for (int j=0;j<ng;j++) {
        if (run(&g[j],p,repeat,&budget,out+j)!=1) return -1;
    }
    return 1000000000-budget;
}
