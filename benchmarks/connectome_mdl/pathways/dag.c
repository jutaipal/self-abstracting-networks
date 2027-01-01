/* CSR with integer indices. Replace each internal node by its weighted
   combination of terminal rows. Sink rows are initialised by the caller. */
#include <stdlib.h>
int backward(int n,int m,const int *p,const int *j,const double *q,double *h) {
    int *d=calloc(n,sizeof(int)),*order=malloc(n*sizeof(int));
    if (!d || !order) {free(d);free(order);return -1;}
    for (int e=0;e<p[n];e++) d[j[e]]++;
    int b=0;
    for (int i=0;i<n;i++) if (!d[i]) order[b++]=i;
    for (int a=0;a<b;a++) {
        int i=order[a];
        for (int e=p[i];e<p[i+1];e++) if (--d[j[e]]==0) order[b++]=j[e];
    }
    if (b==n) for (int a=b-1;a>=0;a--) {
        int i=order[a];
        for (int e=p[i];e<p[i+1];e++) {
            const double *in=h+j[e]*m;
            double *out=h+i*m;
            for (int k=0;k<m;k++) out[k]+=q[e]*in[k];
        }
    }
    free(d);free(order);
    return n-b;
}
