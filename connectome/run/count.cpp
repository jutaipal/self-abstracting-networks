// Enumerate connected induced triples once. Accumulate shared-target and path statistics.
#include <vector>
#include <cstdint>
using namespace std;
extern "C" void tally(int n, int m, const int *s,const int *t, int64_t *out) {
 vector<vector<int>> nb(n),ins(n);
 vector<unsigned char> a(n*n);
 vector<int> common(n*n);
 for(int e=0;e<m;e++){
  int i=s[e],j=t[e];
  if(!a[j*n+i]) { nb[i].push_back(j); nb[j].push_back(i); }
  else out[64]++;
  a[i*n+j]=1;
  ins[j].push_back(i);
 }
 for(int i=0;i<n;i++){
  auto &v=nb[i];
  for(int b=0;b<(int)v.size();b++){
   int j=v[b];
   for(int c=0;c<b;c++){
    int k=v[c];
    int edge=a[j*n+k]+2*a[k*n+j];
    if(edge && (i>j || i>k))continue;
    int key=a[i*n+j]+2*a[j*n+i]+4*a[i*n+k]+8*a[k*n+i]+16*edge;
    out[key]++;
   }
  }
  auto &u=ins[i];
  for(int j:u)for(int k:u)if(j<k){
   int prev=common[j*n+k]++;
   out[65]+=prev;
   out[66]+=(prev==1);
   out[67]+=(prev==2);
   out[68]+=(prev==4);
   out[69]+=(prev==0);
   out[70]+= (a[j*n+k]+a[k*n+j]);
  }
  for(int j:u)for(int k:v)if(k!=j && a[i*n+k])out[71]+=a[k*n+j];
 }
 out[71]/=3;
}
