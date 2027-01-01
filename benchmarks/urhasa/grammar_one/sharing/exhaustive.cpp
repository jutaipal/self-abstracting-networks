// Independent verifier. Visit every nonempty restriction by every informative
// experiment. No symmetry reduction, cost pruning, priors or simulator calls.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <unordered_map>
#include <vector>
using Bits=__uint128_t;
struct Hash {
    size_t operator()(Bits w) const {
        auto a=uint64_t(w), b=uint64_t(w>>64);
        return (a^(b*0x9e3779b97f4a7c15ULL))*0xbf58476d1ce4e5b9ULL;
    }
};
using Depth=std::array<int,2>;
std::vector<Bits> same,positive;
std::unordered_map<Bits,Depth,Hash> memo;
uint64_t transitions=0;
Depth solve(Bits s) {
    if (!(s&(s-1))) return {0,0};
    auto it=memo.find(s);
    if(it!=memo.end())return it->second;
    int first=uint64_t(s)?__builtin_ctzll(uint64_t(s)):64+__builtin_ctzll(uint64_t(s>>64));
    Depth ans={(s&~same[first])?999:0,999};
    for (auto q:positive) {
        Bits yes=s&q, no=s&~q;
        if(!yes||!no) continue;
        ++transitions;
        Depth a=solve(yes), b=solve(no);
        for(int t=0;t<2;t++)
            ans[t]=std::min(ans[t],1+std::max(a[t],b[t]));
    }
    memo.emplace(s,ans);
    return ans;
}
int main() {
    int n,m;
    if(!(std::cin>>n>>m)||n<=0||n>=128||m<=0||m>20)return 2;
    positive.resize(m);
    std::vector<int> label(n);
    std::vector<unsigned> rows(n);
    for(int i=0;i<n;i++){
        if(!(std::cin>>label[i]>>rows[i]))return 3;
        for(int j=0;j<m;j++)if((rows[i]>>j)&1u) positive[j]|=Bits(1)<<i;
    }
    same.resize(n);
    for(int i=0;i<n;i++)for(int j=0;j<n;j++)
        if(label[i]==label[j])same[i]|=Bits(1)<<j;
    Depth d=solve((Bits(1)<<n)-1);
    std::cout<<d[0]<<" "<<d[1]<<" "<<memo.size()<<" "<<transitions<<"\n";
    // Fixed batches certified by separating all pairs of incompatible worlds.
    for(int t=0;t<2;t++){
        std::vector<int> counts(m+1);
        int best=m+1, chosen=-1;
        for(unsigned b=0;b<(1u<<m);b++){
            bool valid=true;
            for(int i=0;i<n&&valid;i++)for(int j=0;j<i;j++)
                if((t||label[i]!=label[j])&&!(b&(rows[i]^rows[j]))){valid=false;break;}
            if(valid) {
                int size=__builtin_popcount(b);
                counts[size]++;
                if(size<best)best=size,chosen=b;
            }
        }
        std::cout<<best<<" "<<chosen;
        for(auto nvalid:counts)std::cout<<" "<<nvalid;
        std::cout<<"\n";
    }
}
