/* Two orientations for every pair of physical actuator addresses.
 * Meter flag-dependent installation separately from the common target.
 * The same address list at ticks [0,N) with the same initial state is
 * checked byte for byte. These are logical, not wall-clock, ticks. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { M=131072, N=2*M, BLOCKS=24 };
static uint8_t packet[M/8];
static uint32_t map[N], identity[N], logical[N], direct[N], tape[N], actual[N], reference[N];
static uint64_t rng;

static uint32_t next32(void) {
    uint64_t x=(rng+=UINT64_C(0x9e3779b97f4a7c15));
    x=(x^(x>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    x=(x^(x>>27))*UINT64_C(0x94d049bb133111eb);
    return (uint32_t)((x^(x>>31))>>32);
}
static void shuffle(uint32_t *a,uint32_t n) {
    for (unsigned i=0;i<n;i++) a[i]=i;
    while (n>1) {
        uint32_t v,low=(-n)%n;
        do { v=next32(); } while(v<low);
        unsigned j=v%n;
        --n;
        uint32_t t=a[n]; a[n]=a[j]; a[j]=t;
    }
}
static uint64_t now(void) {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t)) {perror("clock_gettime");exit(2);}
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static uint32_t orient(const uint8_t *p,uint32_t i) {
    return (p[i/8]>>(i%8))&1u;
}
static void install(volatile uint32_t *dest,const uint8_t *p,unsigned start,unsigned end) {
    for (unsigned i=start;i<end;i++) {
        uint32_t o=orient(p,i);
        dest[2*i]=2*i+o;
        dest[2*i+1]=2*i+1-o;
    }
}
static unsigned consume(const volatile uint8_t *p) {
    unsigned t=0;
    for (unsigned j=0;j<M/8;j++) t+=p[j];
    return t;
}
static void decode(uint32_t *dst,const uint32_t *dict,const uint32_t *request) {
    for (unsigned j=0;j<N;j++) dst[j]=dict[request[j]];
}
static void actuate(volatile uint32_t *state,const uint32_t *address) {
    for (uint32_t tick=0;tick<N;tick++)
        state[address[tick]]+=tick+1;
}

int main(int argc,char **argv) {
    if(argc!=2 || !(rng=strtoull(argv[1],NULL,10))) return 2;
    uint64_t seed=rng;
    for (unsigned j=0;j<N;j++) identity[j]=j;
    puts("seed,block,order,padded,large,fresh,mapped,packet_bytes,checksum,pre_entries,online_entries,pre_ns,online_ns,decode_ns,target_ns,commands");
    for (unsigned b=0;b<BLOCKS;b++) {
        uint32_t order[16];
        shuffle(order,16);
        shuffle(direct,N);
        for (unsigned i=0;i<M/8;i++) packet[i]=(uint8_t)next32();
        unsigned expected=consume(packet);
        for (unsigned j=0;j<N;j++)
            logical[j]=direct[j]^orient(packet,direct[j]/2);
        memset(reference,0,sizeof reference);
        actuate(reference,direct);
        for (unsigned j=0;j<16;j++) {
            unsigned k=order[j],padded=k>>3,large=(k>>2)&1u,fresh=(k>>1)&1u,mapped=k&1u;
            unsigned amount=large ? M:4096;
            /* The common suffix is given side information. Only the
               prefix is variable. The direct branch uses no dictionary. */
            memset(map,255,sizeof map);
            install(map,packet,amount,M);
            unsigned early=(mapped && !fresh) ? amount:0;
            unsigned late=(padded || (mapped && fresh)) ? amount:0;
            /* The padded controller processes an online packet always.
               On bypass the result is unused. On a ready symbolic call
               it overwrites the existing map with exactly the same map. */
            uint64_t start=now();
            install(map,packet,0,early);
            uint64_t ready=now();
            unsigned checksum=consume(packet);
            install(map,packet,0,late);
            uint64_t loaded=now();
            decode(tape,mapped?map:identity,mapped?logical:direct);
            uint64_t end=now();
            assert(checksum==expected);
            assert(memcmp(tape,direct,sizeof tape)==0);
            /* The decoded tape traverses every address, both orientations
               of every pair. Verify calibration on the entire domain. */
            if(mapped) for (unsigned a=0;a<N;a++)
                assert(map[a]==(a^orient(packet,a/2)));
            memset(actual,0,sizeof actual);
            uint64_t release=now();
            actuate(actual,tape);
            uint64_t done=now();
            assert(memcmp(actual,reference,sizeof actual)==0);
            printf("%" PRIu64 ",%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%u\n",
                   seed,b,j,padded,large,fresh,mapped,M/8,checksum,early,late,
                   ready-start,loaded-ready,end-loaded,done-release,N);
        }
        if(fflush(stdout)) return 3;
    }
    return 0;
}
