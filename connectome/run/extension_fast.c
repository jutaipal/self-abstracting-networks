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
