#include <algorithm>
#include <cmath>
#include <cstdint>

// Unpack the frozen readout into 4 spatial bins and a score per motif.
// Assign each max to its first maximiser. Linear terms stay at their source.
extern "C" void unpack(int n, int m, const uint8_t* X, const int* widths,
                       const double* pwm, const double* b, double* output) {
    #pragma omp parallel for schedule(static)
    for (int i=0; i<n; ++i) {
        auto x=X+80*i;
        auto out=output+i*(3*m+12);
        for (int k=0; k<80; ++k) {
            double t=b[x[k]];
            if (k>=1) t+=b[4+4*x[k-1]+x[k]];
            if (k>=2) t+=b[20+16*x[k-2]+4*x[k-1]+x[k]];
            out[3*m+k/20]+=t;
        }
        auto p=pwm;
        for (int j=0; j<m; ++j) {
            int w=widths[j], len=81-w, best=0;
            double zbin[4]={}, peak=0;
            for (int strand=0; strand<2; ++strand) {
                int id=strand*m+j;
                auto bs=b+84+3*m+5*id;
                auto bm=b+84+13*m+5*id;
                double z[80]={}, maxs[5]={};
                int bins[5]={};
                for (int u=0;u<w;++u) {
                    auto a=p+4*(strand?w-1-u:u);
                    for(int t=0;t<len;++t) z[t]+=a[strand?3-x[t+u]:x[t+u]];
                }
                for (int t=0;t<len;++t) if(z[t]>0) {
                    double a=std::expm1(std::min(5.,z[t]));
                    double center=t+.5*(w-1), v=4*center/79;
                    int bin=int(center/20),h=std::min(int(v),3);
                    if (a>peak) { peak=a; best=bin; }
                    out[2*m+j]+=a;
                    zbin[bin]+=b[84+m+id]*a;
                    for(int u=h;u<=h+1;++u) {
                        double s=a*(1-std::abs(v-u));
                        zbin[bin]+=bs[u]*s;
                        if (s>maxs[u]) { maxs[u]=s; bins[u]=bin; }
                    }
                }
                for(int h=0;h<5;++h) zbin[bins[h]]+=bm[h]*maxs[h];
            }
            zbin[best]+=b[84+j]*peak;
            out[m+j]=peak;
            for(int k=0;k<4;++k) {
                out[j]+=zbin[k];
                out[3*m+(zbin[k]>=0?4:8)+k]+=zbin[k];
            }
            p+=4*w;
        }
    }
}
