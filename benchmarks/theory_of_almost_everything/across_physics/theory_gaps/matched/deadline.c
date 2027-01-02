/* The policy channel returns one bit only. Raw times go to a separate log. */
#define main controller_main
#include "controller.c"
#undef main

static uint32_t scratch[N];
static void units(unsigned n) {
    for (unsigned j=0;j<n;j++) install(scratch,packet,0,M/2);
}
static uint64_t calibrate(FILE *f,unsigned id,unsigned expected) {
    uint64_t samples[5];
    for (int j=0;j<5;j++) {
        uint64_t t=now();
        unsigned check=consume(packet);
        units(16);
        uint64_t elapsed=now()-t;
        assert(check==expected);
        fprintf(f,"%u,cal,-1,%d,%" PRIu64 ",0,-1\n",id,j,elapsed);
        int i=j;
        while (i>0 && samples[i-1]>elapsed) {
            samples[i]=samples[i-1];
            --i;
        }
        samples[i]=elapsed;
    }
    return samples[2]*33/32;
}
int main(int argc,char **argv) {
    if(argc!=3) return 2;
    uint64_t seed=strtoull(argv[1],NULL,10);
    FILE *f=fopen(argv[2],"wx");
    if(!f) {perror("audit");return 3;}
    fputs("id,method,arm,units,elapsed_ns,deadline_ns,bit\n",f);
    for(unsigned i=0;i<N;i++) identity[i]=i;
    unsigned id,b,c,fee,mirror;
    int count;
    while ((count=scanf("%u%u%u%u%u",&id,&b,&c,&fee,&mirror))==5) {
        assert(b>=8 && b<=15 && c<=1 && (fee==0 || fee==2) && mirror<=1);
        rng=seed*100+b;
        shuffle(direct,N);
        for (unsigned i=0;i<M/8;i++) packet[i]=(uint8_t)next32();
        unsigned expected=consume(packet);
        for (unsigned j=0;j<N;j++) logical[j]=direct[j]^orient(packet,direct[j]/2);
        memset(reference,0,sizeof reference);
        actuate(reference,direct);
        uint64_t deadline=calibrate(f,id,expected);
        unsigned method,arm,k;
        for (;;) {
            if(scanf("%u%u%u",&method,&arm,&k)!=3) return 6;
            if(method==2) break;
            assert(method<2 && arm<3 && k>=1 && k<=16);
            unsigned late=arm==1 && c;
            memset(map,255,sizeof map);
            if(!late && arm!=2) install(map,packet,0,M);
            uint64_t t=now();
            unsigned checksum=consume(packet);
            units(16-b);
            if(arm==1 || (arm==2 && mirror)) units(fee);
            if(late) install(map,packet,0,M);
            units(k);
            uint64_t elapsed=now()-t;
            assert(checksum==expected);
            decode(tape,arm==2?identity:map,arm==2?direct:logical);
            assert(memcmp(tape,direct,sizeof tape)==0);
            memset(actual,0,sizeof actual);
            actuate(actual,tape);
            assert(memcmp(actual,reference,sizeof actual)==0);
            int bit=elapsed<=deadline;
            fprintf(f,"%u,%u,%u,%u,%" PRIu64 ",%" PRIu64 ",%d\n",id,method,arm,k,elapsed,deadline,bit);
            printf("%d\n",bit);
            if(fflush(stdout)) return 4;
        }
    }
    if(count!=EOF || fclose(f)) return 5;
    return 0;
}
