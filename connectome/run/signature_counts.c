#include <stdint.h>
#include <stdlib.h>
/* Caller supplies contiguous, checked arrays. Edge order matches np.argwhere. */
int64_t switches(uint8_t *a,const uint8_t *mask,int64_t n,int64_t *e,
                 int64_t m,const int64_t *draw,int64_t steps){
    int64_t *pos=calloc((size_t)n*n,sizeof(*pos));
    if(!pos)return -1;
    for(int64_t i=0;i<m;i++)pos[e[2*i]*n+e[2*i+1]]=i;
    int64_t accepted=0;
    for(int64_t t=0;t<steps;t++){
        int64_t i=draw[2*t],j=draw[2*t+1];
        int64_t x=e[2*i],y=e[2*i+1],z=e[2*j],w=e[2*j+1];
        if(x==z||x==w||y==z||y==w||a[x*n+w]||a[z*n+y])continue;
        if(a[y*n+x]!=a[w*n+z]||a[w*n+x]||a[y*n+z])continue;
        if(mask[x*n+y]||mask[z*n+w]||mask[x*n+w]||mask[z*n+y])continue;
        if(a[y*n+x]){
            int64_t p=pos[y*n+x],q=pos[w*n+z];
            a[y*n+x]=a[w*n+z]=0;
            a[y*n+z]=a[w*n+x]=1;
            e[2*p+1]=z;e[2*q+1]=x;
            pos[y*n+z]=p;pos[w*n+x]=q;
        }
        a[x*n+y]=a[z*n+w]=0;
        a[x*n+w]=a[z*n+y]=1;
        e[2*i+1]=w;e[2*j+1]=y;
        pos[x*n+w]=i;pos[z*n+y]=j;
        accepted++;
    }
    free(pos);
    return accepted;
}

void signatures(const uint8_t *a,int64_t n,const int64_t *emb,
                int64_t rows,int64_t k,uint64_t *out){
    for(int64_t r=0;r<rows;r++){
        const int64_t *p=emb+r*k;
        for(int64_t v=0;v<n;v++){
            uint64_t s=0;
            for(int64_t i=0;i<k;i++){
                int64_t u=p[i];
                if(u==v){s=0;break;}
                s|=(uint64_t)a[u*n+v]<<i;
                s|=(uint64_t)a[v*n+u]<<(i+k);
            }
            out[r*n+v]=s;
        }
    }
}

/* Canonical directed incidence of a reciprocal four-clique plus u[,v].
   Sort parent positions by u incidence first, then v, high digits first
   at low bit positions. Keep the two extra vertices' mutual edges. */
static unsigned code(const uint8_t *a,int64_t n,const int64_t *p,int64_t u,int64_t v){
    unsigned d[4],x=0,y=0;
    for(int i=0;i<4;i++){
        int64_t h=p[i];
        unsigned f=a[h*n+u]+2*a[u*n+h];
        unsigned g=v<0?0:a[h*n+v]+2*a[v*n+h];
        int j=i;
        while(j && d[j-1]<4*f+g){d[j]=d[j-1];j--;}
        d[j]=4*f+g;
    }
    for(int i=0;i<4;i++){
        x|=((d[i]>>2)&1)<<i | ((d[i]>>3)&1)<<(4+i);
        y|=(d[i]&1)<<i | ((d[i]>>1)&1)<<(5+i);
    }
    if(v>=0)y|=a[u*n+v]<<4 | a[v*n+u]<<9;
    if(!x || (v>=0 && !y))return UINT32_MAX;
    return (x<<10)|y;
}
static unsigned best(const uint8_t *a,int64_t n,const int64_t *p,int64_t u,int64_t v){
    unsigned k=code(a,n,p,u,v);
    if(v<0)return k;
    unsigned l=code(a,n,p,v,u);
    return k<l?k:l;
}
static int contains(const int64_t *p,int64_t u){
    return p[0]==u||p[1]==u||p[2]==u||p[3]==u;
}
void histogram(const uint8_t *a,int64_t n,const int64_t *seeds,int64_t num,
               int width,int64_t *hist){
    for(int64_t i=0;i<num;i++){
        const int64_t *p=seeds+4*i;
        for(int64_t u=0;u<n;u++){
            if(contains(p,u)||code(a,n,p,u,-1)==UINT32_MAX)continue;
            for(int64_t v=-1;v<(width==1?0:n);v++){
                if(v>=0){
                    if(u==v||contains(p,v))continue;
                    int linked=code(a,n,p,v,-1)!=UINT32_MAX;
                    if(linked ? v<u : !(a[u*n+v]||a[v*n+u]))continue;
                }
                unsigned k=best(a,n,p,u,v);
                if(k==UINT32_MAX)continue;
                /* Count each vertex set once per key across overlapping seeds. */
                int duplicate=0;
                for(int64_t j=0;j<i&&!duplicate;j++){
                    const int64_t *q=seeds+4*j;
                    int64_t r[3]={-1,-1,-1},s[6]={p[0],p[1],p[2],p[3],u,v};
                    int t=0;
                    for(int h=0;h<(v<0?5:6)&&t<3;h++)
                        if(!contains(q,s[h]))r[t++]=s[h];
                    if(t==(v<0?1:2)&&best(a,n,q,r[0],r[1])==k)duplicate=1;
                }
                if(!duplicate)hist[k]++;
            }
        }
    }
}

/* Exact unique (signature, vertex set) counts for arbitrary parent roles.
   A hash is only an index. Check the stored vertices on every matching key. */
typedef struct {uint64_t key; int32_t row,u,v;} Entry;
static uint64_t mix(uint64_t x){
    x=(x^(x>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    x=(x^(x>>27))*UINT64_C(0x94d049bb133111eb);
    return x^(x>>31);
}
static uint64_t perm(uint64_t x,const int64_t *o,int k){
    uint64_t s=0;
    for(int i=0;i<k;i++)
        s|=((x>>o[i])&1)<<i | ((x>>(o[i]+k))&1)<<(i+k);
    return s;
}
static uint64_t second(uint64_t x,int k,int forward,int reverse){
    uint64_t low=(1ULL<<k)-1;
    return (x&low)|((x&~low)<<1)|((uint64_t)forward<<k)|((uint64_t)reverse<<(2*k+1));
}
static int same(const Entry *e,const int64_t *emb,int k,const int *mark,int row){
    const int64_t *p=emb+(int64_t)e->row*k;
    if(mark[e->u]!=row || (e->v>=0 && mark[e->v]!=row))return 0;
    for(int i=0;i<k;i++)if(mark[p[i]]!=row)return 0;
    return 1;
}
int64_t deep_counts(const uint8_t *a,int64_t n,const int64_t *emb,int rows,int k,
                    const int64_t *orders,int no,int width,int64_t cap,uint64_t *keys,uint64_t bucket,uint64_t buckets){
    Entry *table=calloc((size_t)cap*2,sizeof(Entry));
    int *mark=calloc(n,sizeof(int));
    uint64_t *s=malloc(n*sizeof(*s)),*h=malloc(n*sizeof(*h));
    int64_t used=0;
    if(!table||!mark||!s||!h){used=-1;goto done;}
    for(int i=0;i<n;i++)h[i]=mix(i+1);
    for(int r=0;r<rows;r++){
        int id=r+1;
        const int64_t *p=emb+(int64_t)r*k;
        uint64_t base=0;
        for(int i=0;i<k;i++){mark[p[i]]=id;base^=h[p[i]];}
        signatures(a,n,p,1,k,s);
        for(int u=0;u<n;u++){
            uint64_t x=s[u];
            if(!x)continue;
            int skip=0;
            for(int t=1;t<no;t++)if(perm(x,orders+t*k,k)<x){skip=1;break;}
            if(skip)continue;
            mark[u]=id;
            for(int v=-1;v<(width==1?0:n);v++){
                uint64_t y=0;
                if(v>=0){
                    if(mark[v]==id)continue;
                    int f=a[u*n+v],b=a[v*n+u];
                    y=second(s[v],k,f,b);
                    if(!y)continue;
                    int reject=0;
                    for(int t=0;t<no;t++){
                        uint64_t z=t?perm(s[v],orders+t*k,k):s[v];
                        uint64_t w=t?perm(x,orders+t*k,k):x;
                        if((w==x && z<s[v]) || (z && (z<x || (z==x && second(w,k,b,f)<y)))){
                            reject=1;break;
                        }
                    }
                    if(reject)continue;
                    mark[v]=id;
                }
                uint64_t key=(x<<(2*k+2))|y;
                if((mix(key)&(buckets-1))!=bucket){if(v>=0)mark[v]=0;continue;}
                uint64_t mask=2*cap-1,slot=(base^h[u]^(v<0?0:h[v])^mix(key))&mask;
                while(table[slot].key && !(table[slot].key==key && same(table+slot,emb,k,mark,id)))
                    slot=(slot+1)&mask;
                if(!table[slot].key){
                    if(used==cap){used=-2;goto done;}
                    table[slot]=(Entry){key,r,u,v};
                    keys[used++]=key;
                }
                if(v>=0)mark[v]=0;
            }
            mark[u]=0;
        }
    }
done:
    free(table);free(mark);free(s);free(h);
    return used;
}
