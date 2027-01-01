// Ternary states: digit 2 = unknown, 0/1 = measured. Each query resolves
// one digit. The label represents a whole collection of four-site tables.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

struct Node {
    int label=-1;
    int d=0;
    int8_t next[2]={-1,-1};
    double total[2]={0.,0.};
    double cost[2]={0.,0.};
};
int main(){
    int n;
    if(!(std::cin>>n) || n<0 || n>14) return 1;
    std::vector<int> pow3(n+1,1);
    for(int j=0;j<n;++j) pow3[j+1]=pow3[j]*3;
    std::vector<Node> nodes(pow3[n]);
    for(int i=0;i<(1<<n);++i){
        int z=0;
        for(int j=0;j<n;++j) if(i&(1<<j))z+=pow3[j];
        auto &v=nodes[z];
        v.total[0]=1;
        if(!(std::cin>>v.label>>v.total[1])||v.label<0||!(v.total[1]>0)) return 2;
    }
    for(int z=0;z<pow3[n];++z){
        auto &v=nodes[z];
        if(v.label>=0) continue;
        v.d=n+1;
        int t=z;
        for(int j=0;j<n;++j,t/=3) if(t%3==2){
            const auto &a=nodes[z-2*pow3[j]], &b=nodes[z-pow3[j]];
            for(int u=0;u<2;++u) v.total[u]=a.total[u]+b.total[u];
            if(a.label>=0 && a.label==b.label){
                v.label=a.label;
                v.d=0;
                break;
            }
            int depth=1+std::max(a.d,b.d);
            if(depth>v.d) continue;
            for(int u=0;u<2;++u){
                double price=v.total[u]+a.cost[u]+b.cost[u];
                if(depth<v.d || price<v.cost[u]-1e-12*v.total[u]){
                    v.next[u]=j;
                    v.cost[u]=price;
                }
            }
            v.d=depth;
        }
    }
    // Export the full policy, not just the evaluated path.
    for(const auto &v:nodes){
        std::cout.put(static_cast<char>(v.d));
        for(auto j:v.next) std::cout.put(static_cast<char>(j));
    }
    return std::cout ? 0 : 3;
}
