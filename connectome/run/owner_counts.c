/* Exact extension histogram by ownership of the complete vertex set.
   All parent subsets of a child are considered once by its lowest-index
   valid parent. Emit the union of signatures from those subsets.
   Only parents, adjacency lists and signature counts occupy persistent memory. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

typedef struct {uint64_t key,count;} Bin;
typedef struct {int group,u,v;} Match;
typedef struct {uint64_t key,count;int v;} LocalBin;
typedef struct {
    const uint8_t *a;
    int n,k,no,width,ng;
    const int64_t *parents,*emb,*offsets,*orders;
    const uint8_t *full;
    uint64_t *hash, *vh;
    int *index, *un, *common, *start, *adj, *mark, *near;
    uint64_t *s, *keys, *freq;
    uint64_t *cachein,*cacheout;
    size_t indexmask,hcap,hsize;
    Bin *hist;
    LocalBin *local;size_t lmask;
    uint64_t *records;int *bstart,*bsize,*bindex;
    int err,connected;
    uint8_t *earlier;
} State;
static uint64_t mix(uint64_t x){
    x=(x^(x>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    x=(x^(x>>27))*UINT64_C(0x94d049bb133111eb);
    return x^(x>>31);
}
static uint64_t perm(uint64_t x,const int64_t *o,int k){
    uint64_t s=0;
    for(int i=0;i<k;i++)s|=((x>>o[i])&1)<<i | ((x>>(o[i]+k))&1)<<(i+k);
    return s;
}
static uint64_t pairkey(uint64_t x,uint64_t y,int k,int f,int b){
    uint64_t low=(1ULL<<k)-1;
    return (x<<(2*k+2))|(y&low)|((y&~low)<<1)|((uint64_t)f<<k)|((uint64_t)b<<(2*k+1));
}
#define CACHE_SIZE (1u<<18)
static uint64_t canonical(State *s,uint64_t x,uint64_t y,int f,int b,int two){
    int k=s->k;
    uint64_t raw=two?pairkey(x,y,k,f,b):x<<(2*k+2);
    /* One- and two-node keys cannot collide: the latter has nonzero suffix. */
    if(!x){if(!two || !y)return 0;return canonical(s,y,x,b,f,1);}
    if(two && !y && !f && !b)return 0;
    size_t at=mix(raw)&(CACHE_SIZE-1);
    if(s->cachein[at]==raw)return s->cacheout[at];
    uint64_t best=UINT64_MAX;
    for(int i=0;i<s->no;i++){
        uint64_t u=i?perm(x,s->orders+i*k,k):x;
        uint64_t v=i?perm(y,s->orders+i*k,k):y;
        uint64_t w=two?pairkey(u,v,k,f,b):u<<(2*k+2);
        if(w<best)best=w;
        if(two && v){w=pairkey(v,u,k,b,f);if(w<best)best=w;}
    }
    s->cachein[at]=raw;s->cacheout[at]=best;
    return best;
}
static uint64_t sig(const State *s,const int64_t *p,int v){
    uint64_t x=0;int k=s->k,n=s->n;
    for(int i=0;i<k;i++){
        x|=(uint64_t)s->a[p[i]*n+v]<<i;
        x|=(uint64_t)s->a[v*(int64_t)n+p[i]]<<(i+k);
    }
    return x;
}
static int insert(State *s,uint64_t key,uint64_t count){
    if(!key||!count)return 1;
    if((s->hsize+1)*2>=s->hcap){
        if(s->hcap>SIZE_MAX/2/sizeof(Bin))return 0;
        size_t cap=2*s->hcap;
        Bin *b=calloc(cap,sizeof(*b));
        if(!b)return 0;
        for(size_t i=0;i<s->hcap;i++)if(s->hist[i].key){
            size_t j=mix(s->hist[i].key)&(cap-1);
            while(b[j].key)j=(j+1)&(cap-1);
            b[j]=s->hist[i];
        }
        free(s->hist);s->hist=b;s->hcap=cap;
    }
    size_t j=mix(key)&(s->hcap-1);
    while(s->hist[j].key && s->hist[j].key!=key)j=(j+1)&(s->hcap-1);
    if(!s->hist[j].key){s->hist[j].key=key;s->hsize++;}
    if(UINT64_MAX-s->hist[j].count<count)return 0;
    s->hist[j].count+=count;
    return 1;
}
/* A hash collision never establishes membership. Check the substituted set. */
static int lookup(State *s,const int64_t *p,uint64_t hash,int i,int j,int u,int v){
    size_t at=mix(hash)&s->indexmask;
    for(;s->index[at];at=(at+1)&s->indexmask){
        int g=s->index[at]-1;
        if(s->hash[g]!=hash)continue;
        const int64_t *q=s->parents+(int64_t)g*s->k;
        int good=1;
        for(int t=0;t<s->k;t++){
            int z=(int)q[t];
            if(z==u||z==v)continue;
            int found=0;
            for(int l=0;l<s->k;l++)if(l!=i&&l!=j&&p[l]==z){found=1;break;}
            if(!found){good=0;break;}
        }
        if(good)return g;
    }
    return -1;
}
/* Return first owner and every other valid parent contained in the child.
   This also works on disconnected parent fixtures: validity means the
   one/two added vertices are reachable from the parent in the weak graph. */
static int consider(State *s,Match *m,int *nm,int g,int u,int v,int current){
    if(g<0)return 1;
    const int64_t *q=s->parents+(int64_t)g*s->k;
    uint64_t x=sig(s,q,u),y=v<0?0:sig(s,q,v);
    if(v<0?!x:(!(x||y) || ((!x||!y)&&!s->a[(int64_t)u*s->n+v]&&!s->a[(int64_t)v*s->n+u])))return 1;
    if(g<current)return 0;
    m[(*nm)++]=(Match){g,u,v};
    return 1;
}
static int owners(State *s,int g,int u,int v,Match *m){
    int nm=1,k=s->k;
    const int64_t *p=s->parents+(int64_t)g*k;
    m[0]=(Match){g,u,v};
    if(!s->un[u]&&(v<0||!s->un[v]))return nm;
    uint64_t h=s->hash[g];
    for(int i=0;i<k;i++)if(!s->common[p[i]]){
        uint64_t h1=h^s->vh[p[i]];
        if(s->un[u]&&!consider(s,m,&nm,lookup(s,p,h1^s->vh[u],i,-1,u,-1),(int)p[i],v,g))return 0;
        if(v>=0&&s->un[v]&&!consider(s,m,&nm,lookup(s,p,h1^s->vh[v],i,-1,v,-1),(int)p[i],u,g))return 0;
        if(v>=0&&s->un[u]&&s->un[v])
            for(int j=i+1;j<k;j++)if(!s->common[p[j]])
                if(!consider(s,m,&nm,lookup(s,p,h1^s->vh[p[j]]^s->vh[u]^s->vh[v],i,j,u,v),(int)p[i],(int)p[j],g))return 0;
    }
    return nm;
}
static void unique_key(State *s,int *nk,uint64_t key){
    if(!key)return;
    for(int i=0;i<*nk;i++)if(s->keys[i]==key)return;
    s->keys[(*nk)++]=key;
}
static void emit_matches(State *s,const Match *m,int nm,uint64_t count){
    int nk=0,k=s->k,n=s->n;
    for(int i=0;i<nm;i++){
        int q=m[i].group,b=m[i].u,c=m[i].v;
        int f=c<0?0:s->a[(int64_t)b*n+c],r=c<0?0:s->a[(int64_t)c*n+b];
        for(int64_t j=s->offsets[q];j<s->offsets[q+1];j++){
            const int64_t *p=s->emb+j*k;
            uint64_t x=sig(s,p,b),y=c<0?0:sig(s,p,c);
            uint64_t key=canonical(s,x,y,f,r,c>=0);
            if(s->full[j])unique_key(s,&nk,key);
            else if(key){
                /* Incomplete orbit: require an orientation actually enumerated. */
                uint64_t raw=c<0?x<<(2*k+2):pairkey(x,y,k,f,r);
                if(x&&raw==key)unique_key(s,&nk,key);
                if(c>=0&&y&&pairkey(y,x,k,r,f)==key)unique_key(s,&nk,key);
            }
        }
    }
    for(int i=0;i<nk;i++)if(!insert(s,s->keys[i],count)){s->err=1;return;}
}
static void emit(State *s,int g,int u,int v,uint64_t count){
    if(s->connected&&(s->earlier[u]||(v>=0&&s->earlier[v])))return;
    Match m[1+2*15+15*14/2];
    int nm=owners(s,g,u,v,m);
    emit_matches(s,m,nm,count);
}
static void local_add(State *s,int *nf,uint64_t code,int v){
    size_t i=mix(code)&s->lmask;
    while(s->local[i].count&&s->local[i].key!=code)i=(i+1)&s->lmask;
    if(!s->local[i].count){
        s->local[i].key=code;s->local[i].v=v;s->freq[(*nf)++]=i;
    }
    s->local[i].count++;
}
static int compare_u64(const void *a,const void *b){
    uint64_t x=*(const uint64_t*)a,y=*(const uint64_t*)b;
    return (x>y)-(x<y);
}
/* Decrease a previously inserted no-edge count; retain its bin to avoid
   breaking linear probing. Every correction corresponds to an actual edge. */
static int decrement(State *s,uint64_t key){
    size_t j=mix(key)&(s->hcap-1);
    while(s->hist[j].key && s->hist[j].key!=key)j=(j+1)&(s->hcap-1);
    if(s->hist[j].key!=key||!s->hist[j].count)return 0;
    s->hist[j].count--;
    return 1;
}
static void outside(State *s,int first,int nn){
    int n=s->n;
    int nf=nn-first;
    for(int i=first;i<nn;i++)s->freq[i-first]=s->s[s->near[i]];
    qsort(s->freq,nf,sizeof(uint64_t),compare_u64);
    /* Histogram for one/two vertices outside the union of all parents.
       Such a child contains just this parent set; no ownership check needed.
       Start from missing internal edges and correct only actual edges. */
    for(int i=0;i<nf;){
        int j=i+1;
        uint64_t x=s->freq[i];
        while(j<nf&&s->freq[j]==x)j++;
        uint64_t count=(uint64_t)(j-i);
        if(!insert(s,canonical(s,x,0,0,0,0),count)){s->err=1;return;}
        if(s->width==2){
            if(!insert(s,canonical(s,x,x,0,0,1),count*(count-1)/2)){s->err=1;return;}
            for(int l=j;l<nf;){
                uint64_t y=s->freq[l];int t=l+1;
                while(t<nf&&s->freq[t]==y)t++;
                if(!insert(s,canonical(s,x,y,0,0,1),count*(uint64_t)(t-l))){s->err=1;return;}
                l=t;
            }
        }
        i=j;
    }
    if(s->width==1)return;
    for(int i=first;i<nn;i++){
        int u=s->near[i];uint64_t x=s->s[u];
        for(int j=s->start[u];j<s->start[u+1];j++){
            int v=s->adj[j];
            if(s->un[v]||s->mark[v])continue;
            uint64_t y=s->s[v];
            if(y&&v<u)continue;
            int f=s->a[(int64_t)u*n+v],b=s->a[(int64_t)v*n+u];
            if(y&&!decrement(s,canonical(s,x,y,0,0,1))){s->err=1;return;}
            if(!insert(s,canonical(s,x,y,f,b,1),1)){s->err=1;return;}
        }
    }
}
/* Exactly one added vertex in the parent union. The minimal parent
   contained in the (k+1)-set owns the whole batch regardless of whether
   it is a valid growth order. Every valid signature is emitted. */
static void mixed(State *s,int g,int first,int nn){
    int k=s->k,n=s->n;
    const int64_t *p=s->parents+(int64_t)g*k;
    int nb=0,nrec=nn-first;
    for(int i=first;i<nn;i++){
        int v=s->near[i];s->records[i-first]=(s->s[v]<<32)|(uint32_t)v;
    }
    qsort(s->records,nrec,sizeof(uint64_t),compare_u64);
    for(int i=0;i<nrec;){
        int j=i+1;uint64_t code=s->records[i]>>32;
        while(j<nrec&&(s->records[j]>>32)==code)j++;
        s->bstart[nb]=i;
        for(int l=i;l<j;l++)s->bindex[(uint32_t)s->records[l]]=nb;
        nb++;i=j;
    }
    s->bstart[nb]=nrec;
    for(int u=0;u<n&&!s->err;u++)if(s->un[u]&&!s->mark[u]){
        int earlier=0,nm=1;
        Match m[16]={{g,u,-1}};
        uint64_t h=s->hash[g]^s->vh[u];
        for(int i=0;i<k;i++)if(!s->common[p[i]]){
            int q=lookup(s,p,h^s->vh[p[i]],i,-1,u,-1);
            if(q>=0&&q<g){earlier=1;break;}
            if(q>=0)m[nm++]=(Match){q,(int)p[i],-1};
        }
        if(earlier)continue;
        int nf=0;
        for(int i=0;i<nb;i++)s->bsize[i]=s->bstart[i+1]-s->bstart[i];
        for(int j=s->start[u];j<s->start[u+1];j++){
            int v=s->adj[j];
            if(s->un[v])continue;
            if(s->s[v])s->bsize[s->bindex[v]]--;
            uint64_t code=(s->s[v]<<2)|s->a[(int64_t)u*n+v]|((uint64_t)s->a[(int64_t)v*n+u]<<1);
            local_add(s,&nf,code,v);
        }
        for(int i=0;i<nb&&!s->err;i++)if(s->bsize[i]>0){
            int v=-1;
            for(int j=s->bstart[i];j<s->bstart[i+1];j++){
                int z=(int)(uint32_t)s->records[j];
                if(!s->a[(int64_t)u*n+z]&&!s->a[(int64_t)z*n+u]){v=z;break;}
            }
            if(v<0){s->err=1;break;}
            for(int j=0;j<nm;j++)m[j].v=v;
            emit_matches(s,m,nm,(uint64_t)s->bsize[i]);
        }
        for(int i=0;i<nf;i++){
            LocalBin *bin=s->local+s->freq[i];
            for(int j=0;j<nm;j++)m[j].v=bin->v;
            if(!s->err)emit_matches(s,m,nm,bin->count);
            bin->count=0;
        }
    }
}
static void group(State *s,int g){
    int n=s->n,k=s->k,nn=0;
    int aggregate=s->offsets[g+1]-s->offsets[g]==1&&s->full[s->offsets[g]];
    const int64_t *p=aggregate?s->emb+s->offsets[g]*k:s->parents+(int64_t)g*k;
    memset(s->s,0,(size_t)n*sizeof(*s->s));
    for(int i=0;i<k;i++)s->mark[p[i]]=1;
    for(int i=0;i<k;i++){
        int u=(int)p[i];
        for(int j=s->start[u];j<s->start[u+1];j++){
            int v=s->adj[j];
            if(s->mark[v])continue;
            if(!s->s[v])s->near[nn++]=v;
            s->s[v]|=(uint64_t)s->a[(int64_t)u*n+v]<<i | (uint64_t)s->a[(int64_t)v*n+u]<<(i+k);
        }
    }
    if(s->connected){
        memset(s->earlier,0,(size_t)n);
        const int64_t *sorted=s->parents+(int64_t)g*k;
        for(int u=0;u<n;u++)if(s->un[u]&&!s->mark[u]){
            uint64_t h=s->hash[g]^s->vh[u];
            for(int i=0;i<k;i++)if(!s->common[sorted[i]]){
                int q=lookup(s,sorted,h^s->vh[sorted[i]],i,-1,u,-1);
                if(q>=0&&q<g){s->earlier[u]=1;break;}
            }
        }
    }
    int first=0;
    {
        for(int i=0;i<nn;i++)if(s->un[s->near[i]]){
            int v=s->near[first];s->near[first++]=s->near[i];s->near[i]=v;
        }
        if(aggregate)outside(s,first,nn);
    }
    for(int i=0;i<nn&&!s->err;i++){
        int u=s->near[i];
        if(i<first||!aggregate)emit(s,g,u,-1,1);
        if(s->width==1)continue;
        if(i<first){for(int j=i+1;j<first&&!s->err;j++)emit(s,g,u,s->near[j],1);}
        else if(!aggregate){for(int j=i+1;j<nn&&!s->err;j++)emit(s,g,u,s->near[j],1);}
        for(int j=s->start[u];j<s->start[u+1]&&!s->err;j++){
            int v=s->adj[j];
            if(!s->mark[v]&&!s->s[v]&&((i<first&&s->un[v])||(i>=first&&!s->un[v]&&!aggregate)))emit(s,g,u,v,1);
        }
    }
    if(s->width==2&&!s->err)mixed(s,g,first,nn);
    for(int i=0;i<k;i++)s->mark[p[i]]=0;
}
int64_t ownership_counts(const uint8_t *a,int n,int k,const int64_t *parents,int ng,
               const int64_t *emb,const int64_t *offsets,const uint8_t *full,
               const int64_t *orders,int no,int width,Bin **output){
    State s={.a=a,.n=n,.k=k,.ng=ng,.parents=parents,.emb=emb,.offsets=offsets,.full=full,
             .orders=orders,.no=no,.width=width};
    *output=NULL;
    if(n<1||k<1||k>15||ng<1||no<1||width<1||width>2)return -2;
    size_t isize=16;
    while(isize<(size_t)ng*2)isize*=2;
    s.indexmask=isize-1;
    s.index=calloc(isize,sizeof(int));s.hash=calloc(ng,sizeof(uint64_t));
    s.vh=malloc((size_t)n*sizeof(uint64_t));s.un=calloc(n,sizeof(int));s.common=calloc(n,sizeof(int));
    s.start=calloc((size_t)n+1,sizeof(int));s.mark=calloc(n,sizeof(int));
    s.earlier=calloc(n,1);s.near=malloc((size_t)n*sizeof(int));s.s=malloc((size_t)n*sizeof(uint64_t));
    s.keys=malloc((size_t)offsets[ng]*sizeof(uint64_t));s.freq=malloc((size_t)n*sizeof(uint64_t));
    s.cachein=calloc(CACHE_SIZE,sizeof(uint64_t));s.cacheout=malloc(CACHE_SIZE*sizeof(uint64_t));
    s.hcap=1024;s.hist=calloc(s.hcap,sizeof(Bin));
    size_t lsize=16;while(lsize<(size_t)n*2)lsize*=2;
    s.lmask=lsize-1;s.local=calloc(lsize,sizeof(LocalBin));
    s.records=malloc((size_t)n*sizeof(uint64_t));s.bstart=malloc(((size_t)n+1)*sizeof(int));
    s.bsize=malloc((size_t)n*sizeof(int));s.bindex=malloc((size_t)n*sizeof(int));
    int64_t result=-1;
    if(!s.index||!s.hash||!s.vh||!s.un||!s.common||!s.start||!s.mark||!s.earlier||!s.near||!s.s||!s.keys||!s.freq||!s.cachein||!s.cacheout||!s.hist||!s.local||!s.records||!s.bstart||!s.bsize||!s.bindex)goto done;
    for(int i=0;i<n;i++)s.vh[i]=mix((uint64_t)i+1);
    for(int g=0;g<ng;g++){
        for(int i=0;i<k;i++){int64_t v=parents[(int64_t)g*k+i];s.hash[g]^=s.vh[v];s.un[v]++;}
        size_t j=mix(s.hash[g])&s.indexmask;
        while(s.index[j])j=(j+1)&s.indexmask;
        s.index[j]=g+1;
    }
    for(int i=0;i<n;i++)s.common[i]=s.un[i]==ng;
    s.connected=1;
    for(int g=0;g<ng;g++){
        unsigned seen=1,all=(1u<<k)-1;
        const int64_t *p=parents+(int64_t)g*k;
        for(int t=0;t<k&&seen!=all;t++)for(int i=0;i<k;i++)if(seen&(1u<<i))
            for(int j=0;j<k;j++)if(a[p[i]*n+p[j]]||a[p[j]*n+p[i]])seen|=1u<<j;
        if(seen!=all){s.connected=0;break;}
    }
    int64_t edges=0;
    for(int i=0;i<n;i++){
        s.start[i]=(int)edges;
        for(int j=0;j<n;j++)edges+=a[(int64_t)i*n+j]||a[(int64_t)j*n+i];
        if(edges>INT_MAX)goto done;
    }
    s.start[n]=(int)edges;s.adj=malloc((size_t)(edges?edges:1)*sizeof(int));
    if(!s.adj)goto done;
    for(int i=0;i<n;i++){
        int t=s.start[i];
        for(int j=0;j<n;j++)if(a[(int64_t)i*n+j]||a[(int64_t)j*n+i])s.adj[t++]=j;
    }
    for(int g=0;g<ng&&!s.err;g++)group(&s,g);
    if(s.err)goto done;
    /* Compact nonempty bins, retaining allocated pointer for caller free. */
    size_t w=0;
    for(size_t i=0;i<s.hcap;i++)if(s.hist[i].count)s.hist[w++]=s.hist[i];
    *output=s.hist;s.hist=NULL;result=(int64_t)w;
done:
    free(s.index);free(s.hash);free(s.vh);free(s.un);free(s.common);free(s.start);
    free(s.adj);free(s.mark);free(s.earlier);free(s.near);free(s.s);free(s.keys);free(s.freq);free(s.cachein);free(s.cacheout);free(s.hist);free(s.local);free(s.records);free(s.bstart);free(s.bsize);free(s.bindex);
    return result;
}
void free_counts(Bin *p){free(p);}
