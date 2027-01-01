// Whole-trajectory interface to WORLD. Compile with the pinned upstream src.
#include <vector>
#include "world/dio.h"
#include "world/stonemask.h"
#include "world/cheaptrick.h"
#include "world/d4c.h"
#include "world/synthesis.h"

constexpr int fs = 16000, fft = 1024, cols = 513;
constexpr double dt = 5.;
using Rows = std::vector<double *>;
static Rows rows(double *p, int n) {
    Rows r(n);
    for (int i = 0; i < n; ++i) r[i] = p + cols*i;
    return r;
}
extern "C" int analysis(double *x, int nx, double *f0, int n, double *sp, double *ap) {
    if(n != GetSamplesForDIO(fs,nx,dt)) return -1;
    std::vector<double> t(n), raw(n);
    DioOption d;
    InitializeDioOption(&d);
    d.f0_floor = 85; d.f0_ceil = 850; d.frame_period = dt;
    Dio(x,nx,fs,&d,t.data(),raw.data());
    StoneMask(x,nx,fs,t.data(),raw.data(),n,f0);
    if (!sp) return 0;
    CheapTrickOption c;
    InitializeCheapTrickOption(fs,&c);
    if(c.fft_size != fft) return -2;
    CheapTrick(x,nx,fs,t.data(),f0,n,&c,rows(sp,n).data());
    D4COption a;
    InitializeD4COption(&a);
    D4C(x,nx,fs,t.data(),f0,n,fft,&a,rows(ap,n).data());
    return 0;
}
extern "C" void render(double *f0, int n, double *sp, double *ap, double *y) {
    Synthesis(f0,n,rows(sp,n).data(),rows(ap,n).data(),fft,dt,fs,(n-1)*80,y);
}
