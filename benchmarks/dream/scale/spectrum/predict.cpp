#include <cmath>
#include <algorithm>
#include <cstdint>
// CPU replay of the archived position-dependent PWM model.
extern "C" void predict(int n, int m, const uint8_t* X, const int* widths,
        const double* pwm, const double* b, double bias, double* out) {
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++){
        auto x=X+80*i;
        double y=bias;
        for(int k=0;k<80;k++){
            y+=b[x[k]];
            if(k>=1)y+=b[4+4*x[k-1]+x[k]];
            if(k>=2)y+=b[20+16*x[k-2]+4*x[k-1]+x[k]];
        }
        auto p=pwm;
        for(int j=0;j<m;j++){
            int w=widths[j],len=81-w;
            double peak=0;
            for(int strand=0;strand<2;strand++){
                double z[80]={},sums[5]={},maxs[5]={},total=0;
                for(int u=0;u<w;u++){
                    auto a=p+4*(strand?w-1-u:u);
                    for(int t=0;t<len;t++)z[t]+=a[strand?3-x[t+u]:x[t+u]];
                }
                for(int t=0;t<len;t++)if(z[t]>0){
                    double a=std::expm1(std::min(5.,z[t]));
                    total+=a; peak=std::max(peak,a);
                    double v=4*(t+.5*(w-1))/79;
                    int h=std::min(int(v),3);
                    double r=a*(v-h);
                    sums[h]+=a-r; sums[h+1]+=r;
                    maxs[h]=std::max(maxs[h],a-r); maxs[h+1]=std::max(maxs[h+1],r);
                }
                int id=strand*m+j;
                y+=b[84+m+id]*total;
                for(int h=0;h<5;h++)y+=b[84+3*m+5*id+h]*sums[h]+b[84+13*m+5*id+h]*maxs[h];
            }
            y+=b[84+j]*peak;
            p+=4*w;
        }
        out[i]=y;
    }
}
