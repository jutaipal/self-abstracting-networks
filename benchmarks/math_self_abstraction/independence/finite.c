/* Reuse lower certificates in Lagarias's inequality. Positive fixed point only. */
#include <stdio.h>
#include <assert.h>
#include <stdint.h>
enum { N=100000 };
typedef __int128 wide;
static const int64_t S=1000000000000LL;
static int64_t sigma[N+1], h[N+1];

static void bound(wide x, wide *value, wide *slope) {
    assert(S<=x && x<13*(wide)S);
    wide term=S, exp_lo=S;
    for(int k=1;k<=36;k++) {
        term=term*x/(S*k);
        exp_lo+=term;
    }
    wide z=(x-S)*S/(x+S), power=z, log_lo=0;
    for(int k=1;k<=47;k+=2) {
        log_lo+=2*power/k;
        power=(power*z/S)*z/S;
    }
    *value=x+exp_lo*log_lo/S;
    *slope=S+exp_lo*log_lo/S+exp_lo*S/x;
}

int main(void) {
    for(int d=1;d<=N;d++)
        for(int n=d;n<=N;n+=d) sigma[n]+=d;
    for(int n=1;n<=N;n++) h[n]=h[n-1]+S/n;
    assert(h[1]==S && sigma[1]==1);
    printf("method,n,bound_evaluations,failures\n");
    const char *names[]={"direct","record","monotone","tangent"};
    for(int mode=0;mode<4;mode++) {
        wide value=0, slope=0;
        int anchor=1, count=0, bad=0;
        int64_t largest=1;
        for(int n=2;n<=N;n++) {
            wide demand=(wide)S*sigma[n];
            int need = mode==0 || (mode==1 && sigma[n]>largest)
                       || (mode==2 && demand>=value)
                       || (mode==3 && demand>=value+slope*(h[n]-h[anchor])/S);
            if(need) {
                anchor=n;
                count++;
                bound(h[n],&value,&slope);
                if(demand>=value) bad++;
            }
            if(sigma[n]>largest) largest=sigma[n];
            if(n==10 || n==100 || n==1000 || n==10000 || n==N)
                printf("%s,%d,%d,%d\n",names[mode],n,count,bad);
        }
        if(bad) return 1;
    }
    return 0;
}
