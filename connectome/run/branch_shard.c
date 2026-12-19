#include <stdint.h>
#include <stdlib.h>
#include <string.h>
/* Root is an ordered directed edge; extra vertices unordered. Induced topology,
   canonical under permutations of extras. Enumerate each rooted set once by
   reverse search: remove largest removable extra vertex. */
typedef struct {int n,k,p[6],*adj,*deg; const uint8_t *a; uint64_t *hist,limit,visits; int stop;} State;
static int connected(State*s,int k,int omit){if(k<2||k>5||omit<2||omit>=k){s->stop=2;return 0;}unsigned seen=1; for(int t=0;t<k;t++)for(int i=0;i<5&&i<k;i++)if((seen>>i)&1)for(int j=0;j<5&&j<k;j++)if(j!=omit&&(s->a[s->p[i]*s->n+s->p[j]]||s->a[s->p[j]*s->n+s->p[i]]))seen|=1u<<j;return seen==(((1u<<k)-1) & ~(1u<<omit));}
static void canon(State*s,int k,int d,uint32_t *best){if(k<2||k>5||d<2||d>k){s->stop=2;return;}if(d==k){uint32_t b=0;int t=0;for(int i=0;i<k;i++)for(int j=0;j<k;j++)if(i!=j)b|=(uint32_t)s->a[s->p[i]*s->n+s->p[j]]<<t++;if(b<*best)*best=b;return;}for(int j=d;j<k;j++){int x=s->p[d];s->p[d]=s->p[j];s->p[j]=x;canon(s,k,d+1,best);x=s->p[d];s->p[d]=s->p[j];s->p[j]=x;}}
static void walk(State*s,int k){if(s->stop)return;if(k<2||k>5||k>s->k){s->stop=2;return;}if(++s->visits>s->limit){s->stop=1;return;}if(k==s->k){uint32_t b=UINT32_MAX;canon(s,k,2,&b);if(!s->stop)s->hist[b]++;return;} /* candidate union; first adjacency list containing v owns it */
for(int i=0;i<k;i++)for(int j=0;j<s->deg[s->p[i]];j++){int v=s->adj[s->p[i]*s->n+j],ok=1;for(int l=0;l<k;l++)if(s->p[l]==v)ok=0;for(int l=0;l<i;l++)if(s->a[s->p[l]*s->n+v]||s->a[v*s->n+s->p[l]])ok=0;if(!ok)continue;s->p[k]=v;for(int l=2;l<k;l++)if(s->p[l]>v&&connected(s,k+1,l)){ok=0;break;}if(ok)walk(s,k+1);if(s->stop)return;}}
/* Dense histogram limited to k<=5 (2^20 bins). */
int branch_counts(const uint8_t*a,int n,int k,uint64_t*hist,uint64_t limit){if(k<2||k>5||n<1||n>46340||!a||!hist)return -1;for(size_t i=0;i<(size_t)n*n;i++)if(a[i]>1||(i%(n+1)==0&&a[i]))return -1;State s={.n=n,.k=k,.a=a,.hist=hist,.limit=limit};s.adj=malloc((size_t)n*n*sizeof(int));s.deg=calloc(n,sizeof(int));if(!s.adj||!s.deg){free(s.adj);free(s.deg);return -1;}for(int i=0;i<n;i++)for(int j=0;j<n;j++)if(i!=j&&(a[i*n+j]||a[j*n+i]))s.adj[i*n+s.deg[i]++]=j;for(int i=0;i<n&&!s.stop;i++)for(int j=0;j<n&&!s.stop;j++)if(i!=j&&a[i*n+j]){s.p[0]=i;s.p[1]=j;walk(&s,2);}free(s.adj);free(s.deg);return s.stop;}
