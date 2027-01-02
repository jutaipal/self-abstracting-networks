/* Matched work, different addresses. Measures only this process's own arrays. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <inttypes.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { SIZE = 1<<20, REPS = 4 };
static uint64_t rng;
static uint32_t next32(void) {
    uint64_t z = (rng += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return (uint32_t)((z ^ (z >> 31)) >> 32);
}
static void shuffle(uint32_t *p, uint32_t n) {
    for (uint32_t i=0;i<n;i++) p[i]=i;
    while (n>1) {
        uint32_t x, skip=(-n)%n;
        do {x=next32();} while(x<skip);
        uint32_t j=x%n;
        --n;
        uint32_t old=p[n]; p[n]=p[j]; p[j]=old;
    }
}
static uint64_t nanos(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)!=0) {perror("clock_gettime");exit(2);}
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static uint64_t payload(uint32_t i) {
    return (i&63u)*307u+17u;
}
static uint64_t run(const volatile uint32_t *perm, const volatile uint64_t *table,
                    uint32_t label_mask, uint32_t route_mask,
                    int concurrent, int lead, uint64_t *sum, uint64_t *count) {
    uint64_t s=0,n=0;
    uint64_t before=nanos();
    #pragma omp parallel num_threads(2) reduction(+:s,n)
    {
        if (omp_get_num_threads()!=2) abort();
        int t=omp_get_thread_num();
        uint32_t lo=concurrent ? t*(SIZE/2u) : 0;
        uint32_t hi=concurrent ? lo+(SIZE/2u) : (t==lead ? SIZE : 0);
        for (int r=0;r<REPS;r++) {
            for (uint32_t j=lo;j<hi;j++) {
                uint32_t label=perm[j]&label_mask;
                /* Consume the label separately so folding cannot delete it.
                   Return the label checksum and payload in different fields. */
                n+=label;
                s+=table[label&route_mask];
            }
        }
    }
    uint64_t elapsed=nanos()-before;
    *sum=s; *count=n;
    return elapsed;
}
int main(int argc,char **argv) {
    if (argc!=3) {fputs("usage: timing SEED BLOCKS\n",stderr);return 2;}
    uint64_t seed=strtoull(argv[1],NULL,10);
    int blocks=atoi(argv[2]);
    assert(blocks>0 && blocks<1000 && seed);
    rng=seed;
    omp_set_dynamic(0);
    uint32_t *perm=malloc(SIZE*sizeof(*perm));
    uint64_t *tables[2]={malloc(SIZE*sizeof(uint64_t)),malloc(SIZE*sizeof(uint64_t))};
    if (!perm || !tables[0] || !tables[1]) return 3;
    uint64_t expected=0;
    for(uint32_t i=0;i<SIZE;i++){
        tables[0][i]=tables[1][i]=payload(i);
        expected+=REPS*payload(i);
    }
    puts("seed,block,order,active,swap,A,P,R,lead,ns,requests,sum_labels,sum_payload");
    for (int block=0;block<blocks;block++) {
        uint32_t order[32];
        shuffle(perm,SIZE);
        shuffle(order,32);
        for (int j=0;j<32;j++) {
            unsigned key=order[j];
            unsigned active=key>>4,swap=(key>>3)&1u;
            unsigned a=(key>>2)&1u,p=(key>>1)&1u,r=key&1u;
            uint32_t mask=a ? SIZE-1u:63u;
            uint32_t route=(active && r) ? SIZE-1u:63u;
            uint64_t s,n;
            uint64_t t=run(perm,tables[r^swap],mask,route,p,block%2,&s,&n);
            assert(t>0 && s==expected && n==(uint64_t)REPS*SIZE*mask/2);
            printf("%" PRIu64 ",%d,%d,%u,%u,%u,%u,%u,%d,%" PRIu64 ",%d,%" PRIu64 ",%" PRIu64 "\n",
                   seed,block,j,active,swap,a,p,r,block%2,t,REPS*SIZE,n,s);
        }
        if (fflush(stdout)) return 4;
    }
    free(perm);free(tables[0]);free(tables[1]);
    return 0;
}
