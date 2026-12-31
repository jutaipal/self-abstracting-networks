/* Include the single-register executor so both use identical Row layout.
 * Extra grammar for an explicit memory ablation. Two OR-writes in order.
 * No shortest paths, BFS or parity logic here. */
#include "scan.c"

static uint64_t update(const Graph *g, const unsigned char *instr, uint64_t *r) {
    uint64_t x=r[instr[0]];
    for (int i=2;i<5;i++) {
        unsigned char op=instr[i];
        if (!op) break;
        if (op=='n') {
            uint64_t z=0;
            while (x) {
                z |= g->neighbors[__builtin_ctzll(x)];
                x &= x-1;
            }
            x=z;
        }
        if (op=='a') x &= g->mask[0];
        if (op=='x') x &= ~r[0];
        if (op=='y') x &= ~r[1];
    }
    return x;
}

static int pair_run(const Graph *g, const unsigned char *p, int *left, double *out) {
    uint64_t r[2]={g->initial,0};
    int cost=2;
    for (int i=2;i<5;i++) cost += (p[i]!=0)+(p[i+5]!=0);
    for (int t=0;t<128;t++) {
        if (*left<cost) return 0;
        *left-=cost;
        uint64_t a=r[0], b=r[1];
        uint64_t next=update(g,p,r);
        r[p[1]] |= next;
        next=update(g,p+5,r);
        r[p[6]] |= next;
        if (a==r[0] && b==r[1]) {
            if (*left<2) return 0;
            *left-=2;
            double total=0;
            while (a) {
                total+=g->weight[__builtin_ctzll(a)];
                a &= a-1;
            }
            *out=total;
            return 1;
        }
    }
    return -1;
}

/* mode 0: search, 1: score one rule on all graphs. */
int machine(const Graph *g,int ng,const unsigned char *codes,int count,int *stats,
            int mode,double *out) {
    for (int i=0;i<count;i++) {
        int j=0;
        stats[1]++;
        for (;j<ng;j++) {
            int ok=pair_run(g+j,codes+10*i,stats,out+j);
            if (ok<0) return -2;
            if (!ok) return -1;
            stats[2]++;
            if (!mode && fabs(out[j]-g[j].label)>1.e-8) break;
        }
        if (j==ng) return i;
    }
    return -1;
}
