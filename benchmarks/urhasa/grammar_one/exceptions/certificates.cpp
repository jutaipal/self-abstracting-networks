// Exact minimal positive certificates of nonmembership. Visit partial
// assignments in increasing Hamming weight of their observation mask.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
int main(){
    constexpr unsigned N=1u<<20;
    unsigned n;
    if(!(std::cin>>n)||!n||n>=N)return 1;
    std::vector<unsigned> good(n),proof(N,0),stamp(N,0);
    for(auto &x:good) if(!(std::cin>>x)||x>=N)return 2;
    unsigned missing=N-n;
    for(int depth=1;depth<=20&&missing;++depth){
        for(unsigned m=1;m<N && missing;++m) if(__builtin_popcount(m)==depth){
            for(auto g:good) stamp[g&m]=m;
            unsigned rest=(N-1)^m;
            for(unsigned a=m;;a=(a-1)&m){
                if(stamp[a]!=m){
                    for(unsigned b=rest;;b=(b-1)&rest){
                        if(!proof[a|b]){
                            proof[a|b]=m;
                            --missing;
                        }
                        if(!b)break;
                    }
                }
                if(!a)break;
            }
        }
    }
    for(auto g:good) if(proof[g])return 3;
    std::cout.write(reinterpret_cast<const char*>(proof.data()),proof.size()*sizeof(unsigned));
    return std::cout && !missing ? 0 : 4;
}
