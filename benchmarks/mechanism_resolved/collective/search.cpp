// Enumerate two-variable 9-mer rectangles, keeping one orientation per pair.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <queue>
#include <vector>
using Group = std::array<int,4>;
using Item = std::pair<double,Group>;
constexpr int V = 1 << 18;
static std::vector<Group> bank;
static int rc(int x) {
    int y = 0;
    for(int i=0;i<9;i++,x>>=2) y = 4*y + 3-(x&3);
    return y;
}
extern "C" int init() {
    if(!bank.empty()) return bank.size();
    bank.reserve(10620000);
    std::vector<int> rev(V);
    for(int x=0;x<V;x++) rev[x]=rc(x);
    for(int i=1;i<V;i*=4) for(int j=i*4;j<V;j*=4)
    for(int x=0;x<V;x++) {
        const int a=(x/i)%4, b=(x/j)%4;
        for(int h=1;h<4-a;h++) for(int k=1;k<4-b;k++) {
            Group g{x, x+h*i, x+k*j, x+h*i+k*j};
            Group other{rev[g[3]],rev[g[1]],rev[g[2]],rev[g[0]]};
            if(g>other) continue;
            for(int& t:g) t=std::min(t,rev[t]);
            std::sort(g.begin(),g.end());
            bank.push_back(g);
        }
    }
    return bank.size();
}
// Columns per word are sum0,count0,sum1,count1. Approximate union
// counts by sums for shortlisting. Python rescores actual row unions.
extern "C" int best(const double* stats, const uint8_t* forbid,
                    const uint8_t* seeds, int gated, int limit, int* out) {
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> heap;
    for(const auto& g:bank) {
        if(gated && !(seeds[g[0]]|seeds[g[1]]|seeds[g[2]]|seeds[g[3]])) continue;
        if(forbid[g[0]]|forbid[g[1]]|forbid[g[2]]|forbid[g[3]]) continue;
        double s=0,n=0,t=0,m=0;
        int prev=-1;
        for(int id:g) {
            if(id==prev) continue;
            const double* p=stats+4*id;
            s+=p[0]; n+=p[1]; t+=p[2]; m+=p[3]; prev=id;
        }
        if(n+m<3) continue;
        double z=s*s/(n+1)+t*t/(m+1);
        if(int(heap.size())==limit && z<=heap.top().first) continue;
        if(int(heap.size())==limit) heap.pop();
        heap.emplace(z,g);
    }
    int count=heap.size();
    while(!heap.empty()) {
        std::copy_n(heap.top().second.begin(),4,out+4*(heap.size()-1));
        heap.pop();
    }
    return count;
}
