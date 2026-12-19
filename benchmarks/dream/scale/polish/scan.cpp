// Both-strand maximum. The first maximizer wins ties. Rows are 2 x 96 padded bytes.
#include <algorithm>
#include <cstdint>
#include <limits>
#ifdef __AVX512BW__
#include <immintrin.h>
#endif

extern "C" void scan(int n,int m,const uint8_t* x,const int* offsets,
                     const float* logw,float* score,uint8_t* winner) {
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;++i) {
        const uint8_t* row=x+192*i;
        for(int j=0;j<m;++j) {
            const int w=offsets[j+1]-offsets[j],len=81-w;
            auto p=logw+4*offsets[j];
            float best=-std::numeric_limits<float>::infinity();
            int arg=0;
#ifdef __AVX512BW__
            __m512 vmax=_mm512_set1_ps(best);
            __m512i pos=_mm512_setzero_si512();
            for(int strand=0;strand<=96;strand+=96)
                for(int t=0;t<len;t+=16) {
                    __m512 z=_mm512_setzero_ps();
                    for(int k=0;k<w;++k) {
                        auto b=_mm_loadu_si128((const __m128i*)(row+strand+t+k));
                        auto q=_mm512_broadcast_f32x4(_mm_loadu_ps(p+4*k));
                        z=_mm512_add_ps(z,_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(b),q));
                    }
                    auto mask=_mm512_cmp_ps_mask(z,vmax,_CMP_GT_OQ);
                    if(len-t<16)mask&=(1u<<(len-t))-1;
                    vmax=_mm512_mask_mov_ps(vmax,mask,z);
                    pos=_mm512_mask_set1_epi32(pos,mask,t+strand);
                }
            best=_mm512_reduce_max_ps(vmax);
            int equal=_mm512_cmp_ps_mask(vmax,_mm512_set1_ps(best),_CMP_EQ_OQ);
            auto lanes=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
            arg=_mm512_mask_reduce_min_epi32(equal,_mm512_add_epi32(pos,lanes));
#else
            for(int strand=0;strand<=96;strand+=96)
                for(int t=0;t<len;++t) {
                    float z=0;
                    for(int k=0;k<w;++k)z+=p[k*4+row[strand+t+k]];
                    if(z>best){best=z;arg=strand+t;}
                }
#endif
            score[i*m+j]=best;
            winner[i*m+j]=arg;
        }
    }
}

// Derivative with respect to each column's log probabilities.
extern "C" void accumulate(int n,int m,const uint8_t* x,const int* offsets,
        const uint8_t* winner,const double* grad,double* out) {
    #pragma omp parallel for schedule(static)
    for(int j=0;j<m;++j) {
        auto p=out+4*offsets[j];
        for(int i=0;i<n;++i) {
            const uint8_t* row=x+192*i+winner[i*m+j];
            const double g=grad[i*m+j];
            for(int k=0;k<offsets[j+1]-offsets[j];++k)p[4*k+row[k]]+=g;
        }
    }
}
