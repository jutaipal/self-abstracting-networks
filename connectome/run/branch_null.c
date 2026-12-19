/* Symmetric degree-preserving proposals, optionally preserving each vertex's
 mutual degree. Rejected proposals count as steps. */
#include <stdint.h>
#include <stdlib.h>
static uint64_t rng(uint64_t *s){*s^=*s>>12;*s^=*s<<25;*s^=*s>>27;return *s*UINT64_C(2685821657736338717);}
uint64_t shuffle(uint8_t *a,int n,uint64_t steps,uint64_t seed,int reciprocal){
 int *u=malloc((size_t)n*n*sizeof(int)),*v=malloc((size_t)n*n*sizeof(int));if(!u||!v){free(u);free(v);return UINT64_MAX;}
 int m=0;for(int i=0;i<n;i++)for(int j=0;j<n;j++)if(a[i*n+j]){u[m]=i;v[m++]=j;}
 uint64_t accepted=0;if(!seed)seed=1;
 if(m<2){free(u);free(v);return 0;}
 for(uint64_t t=0;t<steps;t++){
 int i=rng(&seed)%m,j=rng(&seed)%m,x=u[i],y=v[i],z=u[j],w=v[j];
 if(x==z||x==w||y==z||y==w||a[x*n+w]||a[z*n+y])continue;
 if(reciprocal){
 int b=a[y*n+x],c=a[w*n+z];
 if(b!=c||a[w*n+x]||a[y*n+z])continue;
 if(b){int p=-1,q=-1;for(int l=0;l<m;l++){if(u[l]==y&&v[l]==x)p=l;if(u[l]==w&&v[l]==z)q=l;}if(p<0||q<0){free(u);free(v);return UINT64_MAX;}
 a[y*n+x]=a[w*n+z]=0;a[w*n+x]=a[y*n+z]=1;v[p]=z;v[q]=x;}
 }
 a[x*n+y]=a[z*n+w]=0;a[x*n+w]=a[z*n+y]=1;v[i]=w;v[j]=y;accepted++;
 }
 free(u);free(v);return accepted;
}
