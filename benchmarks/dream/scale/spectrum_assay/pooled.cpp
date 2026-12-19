#include <cstdint>
#include <vector>
#include <algorithm>
#include <omp.h>
// Reproduce the parent's suffix-word encoding without constructing the
// 80*n-entry sparse matrix. Each row is independent.
extern "C" void encode(int n,int L,int k,const uint8_t* x,int32_t* out){
    int offsets[16]={};int total=1<<(2*k);
    for(int j=k-1;j>0;--j){offsets[j]=total;total+=1<<(2*j);}
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++){
        int32_t code=0;
        for(int t=L-1;t>=0;t--){
            code=(code>>2)|(int32_t(x[i*L+t])<<(2*(k-1)));
            int len=std::min(k,L-t);
            out[i*L+t]=offsets[len]+(code>>(2*(k-len)));
        }
    }
}
extern "C" void pooled_dot(int n,int L,const int32_t* idx,const double* a,
                           const double* b,int tilt,double* out){
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++){
        const int32_t* p=idx+i*L;
        double u=0,v=0;
        if(tilt){
            for(int t=0;t<L;t++){
                u+=a[p[t]];v+=(t-(L-1)*.5)*b[p[t]];
            }
        }else for(int t=0;t<L;t++)u+=a[p[t]];
        out[i]=u+v;
    }
}
extern "C" void pooled_adj(int n,int L,int D,const int32_t* idx,
                           const double* y,int tilt,double* out0,double* out1){
    int nt=omp_get_max_threads();
    std::vector<double> a(size_t(nt)*D,0.),b(tilt?size_t(nt)*D:0,0.);
    #pragma omp parallel
    {
        int id=omp_get_thread_num();
        double* u=a.data()+size_t(id)*D;
        double* v=tilt?b.data()+size_t(id)*D:nullptr;
        #pragma omp for schedule(static)
        for(int i=0;i<n;i++){
            double z=y[i];const int32_t* p=idx+i*L;
            if(tilt)for(int t=0;t<L;t++){u[p[t]]+=z;v[p[t]]+=z*(t-(L-1)*.5);}
            else for(int t=0;t<L;t++)u[p[t]]+=z;
        }
    }
    #pragma omp parallel for schedule(static)
    for(int j=0;j<D;j++){
        double u=0,v=0;
        for(int h=0;h<nt;h++){u+=a[size_t(h)*D+j];if(tilt)v+=b[size_t(h)*D+j];}
        out0[j]=u;if(tilt)out1[j]=v;
    }
}
