/* Canonical connected deletion keys for directed, role-coloured graphs up to 8 nodes.
   Order by (colour, in-degree, out-degree), try all unresolved permutations.
   A transposition is pruned only for exact twins. */
#include <stdint.h>
#include <stddef.h>
typedef struct {
    unsigned out[8],in[8],tag[8],p[8],m;
    uint64_t best;
} State;
static void visit(State *s,unsigned left,unsigned depth,uint64_t code){
    if(!left){if(code<s->best)s->best=code;return;}
    unsigned tag=~0u;
    for(unsigned t=left;t;t&=t-1){
        unsigned i=__builtin_ctz(t);
        if(s->tag[i]<tag)tag=s->tag[i];
    }
    unsigned seen=0;
    for(unsigned t=left;t;t&=t-1){
        unsigned i=__builtin_ctz(t);
        if(s->tag[i]!=tag)continue;
        int twin=0;
        for(unsigned z=seen;z;z&=z-1){
            unsigned j=__builtin_ctz(z), mask=s->m&~((1u<<i)|(1u<<j));
            if(!(((s->out[i]^s->out[j])|(s->in[i]^s->in[j]))&mask)
                && ((s->out[i]>>j)&1)==((s->out[j]>>i)&1)){twin=1;break;}
        }
        if(twin)continue;
        seen|=1u<<i;
        uint64_t next=code;
        for(unsigned j=0;j<depth;j++){
            unsigned v=s->p[j];
            next=(next<<2)|((s->out[i]>>v)&1)|(((s->in[i]>>v)&1)<<1);
        }
        s->p[depth]=i;
        visit(s,left^(1u<<i),depth+1,next);
    }
}
/* Output column n is the whole graph. Caller includes the surviving colour
   multiset and size in each key. UINT64_MAX indicates disconnection. */
int deletion_keys(unsigned n,size_t count,const uint8_t *rows,const uint8_t *colour,uint64_t *keys){
    if(n<2||n>8)return -1;
    for(size_t r=0;r<count;r++){
        State s={0};
        for(unsigned i=0;i<n;i++){
            s.out[i]=rows[r*n+i];
            if(s.out[i]>>n || (s.out[i]>>i&1))return -2;
            for(unsigned j=0;j<n;j++)s.in[j]|=((s.out[i]>>j)&1)<<i;
        }
        for(unsigned omit=0;omit<=n;omit++){
            s.m=((1u<<n)-1)&~(1u<<omit);
            unsigned seen=s.m&-s.m,prev=0;
            while(seen!=prev){
                prev=seen;
                for(unsigned t=seen;t;t&=t-1){
                    unsigned v=__builtin_ctz(t);
                    seen|=(s.in[v]|s.out[v])&s.m;
                }
            }
            s.best=UINT64_MAX;
            if(seen==s.m){
                for(unsigned i=0;i<n;i++)
                    s.tag[i]=(colour[i]<<8)+8*__builtin_popcount(s.in[i]&s.m)+__builtin_popcount(s.out[i]&s.m);
                visit(&s,s.m,0,0);
            }
            *keys++=s.best;
        }
    }
    return 0;
}
