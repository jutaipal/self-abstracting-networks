/* Greedy disjoint biclique packing. W is square, sender-major in this orientation.
   Per group, scan common destinations once. The output contains a prefix ledger
   followed (in a second array) by the exact gain lists. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int j, next; } Hit;
typedef struct { int a,b,rule,head,math,saving; } Group;

static int gamma_bits(unsigned v) { return 1 + 2 * (31 - __builtin_clz(v)); }

static int compare(const void *p, const void *q) {
    const Group *x=p, *y=q;
    int64_t d=(int64_t)x->math*y->saving-(int64_t)y->math*x->saving;
    if (d) return (d>0)-(d<0);
    if (x->saving!=y->saving) return y->saving-x->saving;
    if (x->a!=y->a) return x->a-y->a;
    if (x->b!=y->b) return x->b-y->b;
    return x->rule-y->rule;
}

/* Size bounds set by the wrapper. The writer supplies a numeric kernel lookup
   table with 0 for abstention, otherwise (1 + rule index)*256 + gain. */
int pack(int n, int nr, const uint8_t *w, const int *lookup, const int *offset,
         const int *src, const int *choose, const int *row, int capacity,
         int *ledger, int *targets) {
    int ans=-1, nh=0, ng=0, nout=0, used=0;
    int *deg=calloc(n,sizeof(int)), *head=malloc(n*nr*sizeof(int));
    int *active=malloc(n*nr*sizeof(int));
    Hit *hits=malloc((size_t)(capacity+1)*sizeof(Hit));
    Group *groups=malloc((size_t)(capacity/2+1)*sizeof(Group));
    uint8_t *occupied=calloc((size_t)n*n,1);
    if (!deg || !head || !active || !hits || !groups || !occupied) goto cleanup;
    for (int t=0;t<n*nr;t++) head[t]=-1;
    for (int t=0;t<offset[n];t++) deg[src[t]]++;
    for (int a=0;a<n;a++) {
        int count=0;
        for (int j=0;j<n;j++) {
            int x=w[a*n+j];
            if (!x) continue;
            for (int t=offset[j+1]-1;t>=offset[j] && src[t]>a;t--) {
                int b=src[t], code=lookup[256*x+w[b*n+j]];
                if (!code) continue;
                int key=(code/256-1)*n+b;
                if (head[key]==-1) active[count++]=key;
                if (nh>=capacity) { ans=-2; goto cleanup; }
                hits[nh]=(Hit){j,head[key]};
                head[key]=nh++;
            }
        }
        for (int t=0;t<count;t++) {
            int key=active[t], b=key%n, r=key/n, start=head[key];
            head[key]=-1;
            if (hits[start].next==-1) continue;
            int k=0, weights=0, gains=0;
            for (int h=start;h>=0;h=hits[h].next) {
                int j=hits[h].j, x=w[a*n+j], y=w[b*n+j];
                k++; weights+=gamma_bits(x)+gamma_bits(y);
                gains+=gamma_bits(lookup[256*x+y]%256);
            }
            int saving=weights+row[deg[a]]-row[deg[a]-k]+row[deg[b]]-row[deg[b]-k];
            int math=choose[2]+gamma_bits(r+1)+gamma_bits(k-1)+choose[k]+gains;
            groups[ng++]=(Group){a,b,r,start,math,saving>0?saving:1};
        }
    }
    qsort(groups,ng,sizeof(Group),compare);
    for (int t=0;t<ng;t++) {
        Group f=groups[t];
        int a=f.a,b=f.b,r=f.rule,k=0,weights=0,gains=0;
        for (int h=f.head;h>=0;h=hits[h].next) {
            int j=hits[h].j, x=w[a*n+j], y=w[b*n+j];
            if (occupied[a*n+j] || occupied[b*n+j]) continue;
            int g=lookup[256*x+y]%256;
            targets[used+k++]=256*j+g;
            weights+=gamma_bits(x)+gamma_bits(y);
            gains+=gamma_bits(g);
        }
        if (k<2) continue;
        int saving=weights+row[deg[a]]-row[deg[a]-k]+row[deg[b]]-row[deg[b]-k];
        if (saving<=0) continue;
        int math=choose[2]+gamma_bits(r+1)+gamma_bits(k-1)+choose[k]+gains;
        for (int h=0;h<k;h++) {
            int j=targets[used+h]/256;
            occupied[a*n+j]=occupied[b*n+j]=1;
        }
        int entry[]={a,b,r,used,k,saving,math};
        memcpy(ledger+7*nout,entry,sizeof(entry));
        nout++; used+=k; deg[a]-=k; deg[b]-=k;
    }
    ans=nout;
cleanup:
    free(deg); free(head); free(active); free(hits); free(groups); free(occupied);
    return ans;
}

/* Swapping recipients of two occupied cells, without moving sender weights.
   Self contacts are allowed in the sample space just as in the original map. */
int switches(int n, uint8_t *w, int *edges, int steps, const int *draws) {
    int accepted=0;
    for (int h=0;h<steps;h++) {
        int p=draws[2*h],q=draws[2*h+1],i=edges[p],j=edges[q];
        int a=i/n*n+j%n,b=j/n*n+i%n;
        if (w[a] || w[b]) continue;
        w[a]=w[i]; w[b]=w[j]; w[i]=w[j]=0;
        edges[p]=a; edges[q]=b; accepted++;
    }
    return accepted;
}
