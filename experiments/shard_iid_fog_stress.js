// Raw IID samples: gated long-tail regression in heteroskedastic sampling fog.
function experiment(seeds=24){
const dims=[80,...Array(8).fill(12)],T=28,N=2048,NT=4096,prob=[.75,...Array(8).fill(.25/8)],truth=dims.map((d,g)=>Float64Array.from({length:d},(_,j)=>j<(g?3:4)?2.4*(g?5+(g-1)*3+j:j+1)**(-.65)*((j+g)%2?-1:1):0));
function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s};
function dataset(n,r,noise){let G=dims.map(d=>({A:Array.from({length:d},()=>new Float64Array(d)),b:new Float64Array(d),yy:0,n:0})),rows=[];for(let i=0;i<n;i++){let u=r(),g=u<.75?0:1+Math.floor((u-.75)*32),d=dims[g],dose=.5+r(),x=Float64Array.from({length:d},()=>dose*(r()<.5?-1:1)),f=dot(x,truth[g]),y=f+noise[g]*normal(r),s=G[g];s.n++;s.yy+=y*y;for(let j=0;j<d;j++){s.b[j]+=x[j]*y;for(let k=0;k<=j;k++)s.A[j][k]+=x[j]*x[k]}rows.push({g,x,y,f});}for(let s of G)for(let j=0;j<s.b.length;j++)for(let k=0;k<j;k++)s.A[k][j]=s.A[j][k];return {G,rows}}
function inv(A){let n=A.length,M=A.map((v,i)=>Float64Array.from([...v,...Array.from({length:n},(_,j)=>+(i===j))]));for(let j=0;j<n;j++){let q=M[j][j];if(q<1e-9)return null;for(let k=0;k<2*n;k++)M[j][k]/=q;for(let i=0;i<n;i++)if(i!==j){let z=M[i][j];for(let k=0;k<2*n;k++)M[i][k]-=z*M[j][k]}}return M.map(a=>a.slice(n))}
function fit(s,ix,lambda=0){let a=new Float64Array(s.b.length);if(!ix.length)return a;let I=inv(ix.map(i=>ix.map(j=>s.A[i][j]+(i===j?lambda:0))));if(!I)return a;let b=ix.map(i=>s.b[i]);ix.forEach((i,j)=>a[i]=dot(I[j],b));return a}
function pooled(A,B){return A.map((s,g)=>({A:s.A.map((a,i)=>a.map((v,j)=>v+B[g].A[i][j])),b:s.b.map((v,i)=>v+B[g].b[i]),yy:s.yy+B[g].yy,n:s.n+B[g].n}))}
function loss(s,w){return s.yy-2*dot(s.b,w)+w.reduce((v,x,i)=>v+x*dot(s.A[i],w),0)}
function lossAll(S,W,noise,weighted=false){return S.reduce((v,s,g)=>v+loss(s,W[g])/(weighted?noise[g]**2:1),0)}
function support(W){return W.map(w=>Array.from(w.keys()).filter(j=>Math.abs(w[j])>1e-8))}
function maskFit(S,ix){return S.map((s,g)=>fit(s,ix[g]))}
function greedy(A,B,noise,weighted=false){let ix=dims.map(()=>[]),W=maskFit(A,ix),best=W,bestLoss=lossAll(B,W,noise,weighted),bestIx=ix.map(a=>a.slice()),paths=[ix.map(a=>a.slice())];
 for(let step=0;step<80;step++){let bg=-1,bj=-1,score=-Infinity;for(let g=0;g<A.length;g++){let s=A[g],sel=ix[g],I=sel.length?inv(sel.map(i=>sel.map(j=>s.A[i][j]))):[],active=new Set(sel);if(!I)continue;for(let j=0;j<dims[g];j++){if(active.has(j))continue;let r=s.b[j]-dot(s.A[j],W[g]),q=sel.map(i=>s.A[j][i]),den=s.A[j][j]-q.reduce((v,x,i)=>v+x*dot(I[i],q),0);if(den<1e-7)continue;let gain=r*r/den/(weighted?noise[g]**2:1);if(gain>score){score=gain;bg=g;bj=j}}}if(bg<0)break;ix[bg].push(bj);W[bg]=fit(A[bg],ix[bg]);paths.push(ix.map(a=>a.slice()));let l=lossAll(B,W,noise,weighted);if(l<bestLoss){bestLoss=l;bestIx=ix.map(a=>a.slice())}}
 return {bestIx,paths}}
function lassoFit(S,noise,lambda,weighted,standardized){let W=[];for(let g=0;g<S.length;g++){let s=S[g],w=new Float64Array(dims[g]),r=s.b.slice(),scale=weighted?noise[g]**2:1;for(let it=0;it<100;it++){let max=0;for(let j=0;j<w.length;j++){let den=s.A[j][j];if(!den)continue;let penalty=lambda*scale*(standardized?Math.sqrt(den):Math.sqrt(N)),z=r[j]+den*w[j],v=Math.sign(z)*Math.max(0,Math.abs(z)-penalty)/den,d=v-w[j];if(Math.abs(d)<1e-12)continue;w[j]=v;max=Math.max(max,Math.abs(d));for(let k=0;k<w.length;k++)r[k]-=s.A[k][j]*d}if(max<1e-7)break}W.push(w)}return W}
function ridgeFit(S,noise,lambda,weighted){return S.map((s,g)=>fit(s,Array.from(s.b.keys()),lambda*(weighted?noise[g]**2:1)))}
let rows=[];
for(let seed=0;seed<seeds;seed++)for(let task of ["ratio2","ratio4","ratio8","ratio13","homogeneous"]){
let r=rng(55171+(seed+16)*229),noise=dims.map((_,g)=>task==="homogeneous"?1:(g===0?Number(task.slice(5))*.3:.3)),A=dataset(N,r,noise).G,B=dataset(N,r,noise).G,C=pooled(A,B),test=dataset(NT,r,noise).rows;

let estimate=A.map(s=>{let ix=Array.from(s.b.keys()),w=fit(s,ix);return Math.sqrt(Math.max(1e-8,loss(s,w)/Math.max(1,s.n-ix.length)))});
function evidenceFor(ns,za=3.5,zb=2.5){return A.map((s,g)=>{let full=Array.from(s.b.keys()),ia=inv(s.A),ib=inv(B[g].A);if(!ia||!ib)return [];let wa=ia.map(v=>dot(v,s.b)),wb=ib.map(v=>dot(v,B[g].b));return full.filter(j=>Math.abs(wa[j])/(ns[g]*Math.sqrt(ia[j][j]))>za&&Math.sign(wa[j])*wb[j]/(ns[g]*Math.sqrt(ib[j][j]))>zb)})}
let evidence=evidenceFor(noise),ee=evidenceFor(estimate),models={feature:maskFit(C,evidence),feature_est:maskFit(C,ee),feature_est_loose:maskFit(C,evidenceFor(estimate,2,1.5))};
for(let [name,ns,weighted] of [["global",noise,false],["weighted",noise,true],["weighted_est",estimate,true]]){
let p=greedy(A,B,ns,weighted);models[name+"_cv"]=maskFit(C,p.bestIx);models[name+"_28"]=maskFit(C,p.paths[Math.min(T,p.paths.length-1)]);
let best=Infinity,bl=0;for(let l of [0,.25,.5,1,2,3,4,6,8,12,16]){let w=lassoFit(A,ns,l,weighted,true),v=lossAll(B,w,ns,weighted);if(v<best){best=v;bl=l}}models[name+"_lasso"]=lassoFit(C,ns,bl*Math.SQRT2,weighted,true);
}
// Select each group's regularization independently using identical validation observations.
// Fits on pooled samples with same per-observation penalty as discovery.
let groupW=[],groupRefit=[];
for(let g=0;g<dims.length;g++){
 let best=Infinity,bestL=0,bestSupport=null;
 function local(s,lambda){let w=new Float64Array(s.b.length),r=s.b.slice();for(let it=0;it<100;it++){let max=0;for(let j=0;j<w.length;j++){let den=s.A[j][j];if(!den)continue;let z=r[j]+den*w[j],v=Math.sign(z)*Math.max(0,Math.abs(z)-lambda*Math.sqrt(den))/den,d=v-w[j];if(Math.abs(d)<1e-12)continue;w[j]=v;max=Math.max(max,Math.abs(d));for(let k=0;k<w.length;k++)r[k]-=s.A[k][j]*d}if(max<1e-7)break}return w}
 for(let l of [0,.25,.5,1,2,3,4,6,8,12,16]){let w=local(A[g],l*estimate[g]),v=loss(B[g],w);if(v<best){best=v;bestL=l;bestSupport=Array.from(w.keys()).filter(j=>Math.abs(w[j])>1e-8)}}
 groupW.push(local(C[g],bestL*estimate[g]*Math.sqrt(C[g].n/A[g].n)));groupRefit.push(fit(C[g],bestSupport));
}
models.group_lasso=groupW;models.group_lasso_refit=groupRefit;
for(let [method,W] of Object.entries(models)){let hit=0,rare=0,fp=0,excess=0,conditional=0,empirical=0,noisy=0,noiseOnly=0,train=lossAll(C,W,noise)/(2*N);for(let g=0;g<dims.length;g++)for(let j=0;j<dims[g];j++){let b=truth[g][j],e=W[g][j]-b;if(Math.abs(W[g][j])>1e-8){if(b){hit++;if(g)rare++}else fp++}excess+=prob[g]*(13/12)*e*e;if(b)conditional+=e*e/T}for(let t of test){let v=dot(t.x,W[t.g]);empirical+=(v-t.f)**2;noisy+=(v-t.y)**2;noiseOnly+=(t.f-t.y)**2}rows.push({seed:seed+16,task,method,hit,rare,fp,excess,conditional,empirical:empirical/NT,noisy:noisy/NT,noiseOnly:noiseOnly/NT,train})}
}
return rows;
}
const rows=experiment(Number(process.argv[2]||12));const keys=Object.keys(rows[0]);console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
