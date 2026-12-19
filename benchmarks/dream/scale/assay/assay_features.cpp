#include <cmath>
#include <algorithm>
#include <cstdint>
// Feature order agrees with archived linear PWM model: 50 max PWM, 4 mono,
// 16 di, 64 tri counts. No activity argument; test features are DNA only.
extern "C" void extract(int n,int m,const uint8_t* X,const int* widths,
                        const float* pwm,float* out) {
    const int dim=m+84;
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++){
        const uint8_t* x=X+80*i;
        float* f=out+dim*i;
        std::fill(f,f+dim,0.f);
        for(int k=0;k<80;k++){
            f[m+x[k]]++;
            if(k>=1)f[m+4+4*x[k-1]+x[k]]++;
            if(k>=2)f[m+20+16*x[k-2]+4*x[k-1]+x[k]]++;
        }
        auto p=pwm;
        for(int j=0;j<m;j++){
            const int w=widths[j],len=81-w;
            float peak=0;
            for(int strand=0;strand<2;strand++){
                float z[80]={};
                for(int u=0;u<w;u++){
                    auto a=p+4*(strand?w-1-u:u);
                    if(strand){
                        #pragma omp simd
                        for(int t=0;t<len;t++)z[t]+=a[3-x[t+u]];
                    } else {
                        #pragma omp simd
                        for(int t=0;t<len;t++)z[t]+=a[x[t+u]];
                    }
                }
                for(int t=0;t<len;t++)peak=std::max(peak,z[t]);
            }
            f[j]=std::expm1(std::min(5.f,peak));
            p+=4*w;
        }
    }
}
