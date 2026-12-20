// Native exact forward for the additive CNN (same tensor semantics as pilot.py).
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <array>
#include <omp.h>
constexpr int L=80,K=64,W=17,F=128;
extern "C" void predict(int n,const uint8_t* x,const float* kernel,const float* bias,
                        const float* readout,float intercept,double* preds,double* contributions) {
    // Pretranspose to keep the 128 filters contiguous for each nucleotide/offset.
    float weights[W][4][F];
    for(int j=0;j<W;++j)for(int b=0;b<4;++b)for(int k=0;k<K;++k){
        weights[j][b][k]=kernel[(k*4+b)*W+j];
        weights[j][b][k+K]=kernel[(k*4+3-b)*W+(W-1-j)];
    }
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;++i){
        double c[K]={};
        for(int bin=0;bin<4;++bin){
            double sum[F]={},es[F]={};
            float h[20][F];
            double mx[F];std::fill(mx,mx+F,-1e300);
            for(int u=0;u<20;++u){
                int t=20*bin+u;float z[F];
                for(int k=0;k<K;++k)z[k]=z[K+k]=bias[k];
                for(int j=0;j<W;++j){
                    int p=t+j-W/2;if(p<0||p>=L)continue;
                    const float* w=weights[j][x[i*L+p]];
                    #pragma omp simd
                    for(int k=0;k<F;++k)z[k]+=w[k];
                }
                for(int k=0;k<F;++k){
                    double v=(z[k]>20?double(z[k]):std::log1p(std::exp(double(z[k]))))-std::log(2.);
                    h[u][k]=float(v);sum[k]+=h[u][k];mx[k]=std::max(mx[k],double(h[u][k]));
                }
            }
            for(int u=0;u<20;++u)for(int k=0;k<F;++k)es[k]+=std::exp(3.*(h[u][k]-mx[k]));
            for(int k=0;k<F;++k){
                double avg=sum[k]/20., sm=mx[k]+(std::log(es[k])-std::log(20.))/3.;
                int ch=k%K,orientation=k/K;
                const float* r=readout+((ch*2+orientation)*2)*4;
                c[ch]+=avg*r[bin]+sm*r[4+bin];
            }
        }
        double p=intercept;
        for(int k=0;k<K;++k){p+=c[k];contributions[i*K+k]=c[k];}
        preds[i]=p;
    }
}
