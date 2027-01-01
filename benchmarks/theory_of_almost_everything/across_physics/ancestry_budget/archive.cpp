// Exact four-letter archive. The input/output symbol values are 0..3.
// Short-lived internal codec, trusted encoder-generated packets only.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>
using U = uint32_t;
using B = unsigned char;
constexpr U top=1u<<31, quarter=top>>1;

struct Stream {
    B *packet;
    int cap;
    int bits=0, pending=0;
    U lo=0, hi=~0u, v=0;
    void bit(int b) {
        if ((bits>>3)<cap) {
            if (!(bits&7)) packet[bits>>3]=0;
            packet[bits>>3]|=b<<(7-(bits&7));
        }
        ++bits;
    }
    int get() {
        int i=bits++;
        return (i>>3)<cap ? (packet[i>>3]>>(7-(i&7)))&1 : 0;
    }
    void emit(int b) {
        bit(b);
        while(pending>0){bit(1-b); --pending;}
    }
    template<bool decode>
    int step(int x, std::array<int,4>& f) {
        int sum=f[0]+f[1]+f[2]+f[3];
        uint64_t span=uint64_t(hi)-lo+1;
        int start=0;
        if constexpr(decode) {
            int rank=int(((uint64_t(v-lo)+1)*sum-1)/span);
            x=0;
            while(rank>=start+f[x]) {start+=f[x]; ++x;}
        } else {
            for(int t=0;t<x;t++) start+=f[t];
        }
        hi=U(lo+span*(start+f[x])/sum-1);
        lo=U(lo+span*start/sum);
        f[x]+=2;
        if(sum>=8192) for(int& z:f) z=(z+1)/2;
        for(;;) {
            if((lo^hi)<top) {
                if constexpr(!decode) emit(hi>>31);
            } else if((lo&quarter) && !(hi&quarter)) {
                lo-=quarter; hi-=quarter;
                if constexpr(decode) v-=quarter;
                else ++pending;
            } else break;
            lo<<=1; hi=(hi<<1)|1;
            if constexpr(decode) v=(v<<1)|get();
        }
        return x;
    }
};

// The anchor table is rebuilt solely from already available symbols.
// Keep an aligned cursor across isolated substitutions. After a gap,
// the previous k symbols can re-synchronise the cursor at no side cost.
template<bool decode>
int process(B *s, int n, const B *p, int m, int mode, B *packet, int cap, int *stats) {
    Stream a{packet,cap};
    if(!mode) {
        for(int i=0;i<n;i++) {
            if constexpr(decode) {int t=a.get(); s[i]=t*2+a.get();}
            else {a.bit(s[i]>>1); a.bit(s[i]&1);}
        }
        return (a.bits+7)/8;
    }
    if constexpr(decode) for(int z=0;z<32;z++) a.v=(a.v<<1)|a.get();
    std::array<int,4> freq[40];
    for(auto& f:freq) f.fill(1);
    const bool ref=mode>=3 && mode<=6, self=mode==7;
    if(self) {m=n; p=s;}
    int k=m<4096 ? 7 : (m<500000 ? 10 : 12);
    U mask=(1u<<(2*k))-1;
    int width=10;
    while(width<24 && (1<<width)<m*2) ++width;
    std::vector<int> tab((ref||self)?1<<width:0,-1);
    auto bucket=[&](U key){return (key*2654435761u)>>(32-width);};
#ifdef KNOWN_COLUMNS
    constexpr bool aligned=true;
#else
    constexpr bool aligned=false;
#endif
    if(ref && !aligned) {
        U r=0;
        for(int j=0;j<m-1;j++) {
            r=((r<<2)|p[j])&mask;
            if(j+1>=k) tab[bucket(r)]=j+1;
        }
    }
    int j=self ? -1:0;
    U r=0, errors=self ? 65535u:0;
    for(int i=0;i<n;i++){
        int pred=0, ctx=(mode==2)?int(r&15):0;
        if(ref||self) {
            if(i>=k && (!aligned || self)) {
                int pos=tab[bucket(r)];
                if(pos>=k && pos!=j && !std::memcmp(p+pos-k,s+i-k,k) &&
                    (j<k || j>=m || std::memcmp(p+j-k,s+i-k,k))) {
                    j=pos; errors=0;
                }
                if(self) tab[bucket(r)]=i;
            }
            bool valid=j>=0 && j<m && (!self || j<i);
            int h=__builtin_popcount(errors);
            if(valid) pred=p[j];
            if(mode==4) ctx=i%3;
            if(mode>=5) {
                if(!valid || h>5) {ctx=16+(r&15); pred=0;}
                else {
                    int level=(h==0?0:(h<=2?1:2));
                    ctx=mode==6 ? 3*level+i%3 : level;
                }
            }
            if constexpr(!decode) if(mode==3 && valid && p[j]==s[i]) stats[i%3]++;
            if constexpr(!decode) if(mode==3 && valid && h<=5) stats[3]++;
            // A failed self cursor must not catch up to unobserved input.
            if(!valid) j=-1;
        }
        int x=a.step<decode>(decode ? 0 : (s[i]^pred),freq[ctx])^pred;
        if constexpr(decode) s[i]=B(x);
        if(ref||self) {
            errors=((errors<<1)|U(j<0 || p[j]!=x))&65535u;
            if(j>=0) ++j;
        }
        r=((r<<2)|x)&mask;
    }
    if constexpr(!decode) {++a.pending; a.emit(a.lo<quarter?0:1);}
    return decode ? n : (a.bits+7)/8;
}

extern "C" int code(B *s,int n,const B *p,int m,int mode,B *packet,int cap,int decode,int *stats){
    if(decode) return process<true>(s,n,p,m,mode,packet,cap,stats);
    return process<false>(s,n,p,m,mode,packet,cap,stats);
}
