// Feature identities from local contrasts on original profiles, fixed before third-stream NNLS. Node.js.
function experiment(seeds=32){
const L=121,dx=.1,X=Float64Array.from({length:L},(_,i)=>(i-60)*dx),sigma=.8,scales=[.5,.7,1,1.4],widths=Array.from({length:36},(_,i)=>.25+i*.05);
function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s},g=(x,c,w)=>Math.exp(-.5*((x-c)/w)**2),norm=a=>Math.sqrt(dot(a,a)),mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
function kernel(s,d){let h=Math.floor(2.75*s/dx),u=Float64Array.from({length:2*h+1},(_,i)=>(i-h)*dx/s),v=u.map(x=>Math.exp(-.5*x*x)),basis=[];for(let k=0;k<=d;k++){let a=u.map(x=>x**k);for(let b of basis){let z=dot(a,b);a=a.map((v,i)=>v-z*b[i])}let n=norm(a);basis.push(a.map(v=>v/n))}for(let b of basis){let z=dot(v,b);v=v.map((x,i)=>x-z*b[i])}let n=norm(v);return {h,v:v.map(x=>x/n)}}
const ks=scales.map(s=>[1,3,5].map(d=>kernel(s,d)));
function response(y,k){let a=new Float64Array(L).fill(NaN);for(let i=k.h;i<L-k.h;i++){let s=0;for(let j=0;j<k.v.length;j++)s+=k.v[j]*y[i+j-k.h];a[i]=s}return a}
function calibration(k,w){return dot(k.v,k.v.map((_,i)=>g((i-k.h)*dx,0,w)))}
const cal=ks.map(a=>widths.map(w=>a.map(k=>calibration(k,w))));
function widthRatio(s,lo,hi,r){let best=Infinity,wi=0;for(let i=0;i<widths.length;i++){let v=cal[s][i][hi]/Math.max(1e-12,cal[s][i][lo]),err=Math.abs(v-r);if(err<best){best=err;wi=i}}return widths[wi]}
function smooth(y,s=.2){let k=Float64Array.from({length:13},(_,i)=>g((i-6)*dx,0,s)),z=k.reduce((s,v)=>s+v,0);return response(y,{h:6,v:k.map(v=>v/z)})}
function maxima(a){let ix=[];for(let i=1;i<L-1;i++)if(Number.isFinite(a[i])&&a[i]>a[i-1]&&a[i]>=a[i+1])ix.push(i);return ix}
function detect(y,v,n,method){
 let a=ks.map(k=>k.map(z=>response(y,z))),b=ks.map(k=>k.map(z=>response(v,z))),raw=smooth(y),rawMax=maxima(raw),cands=[],se=sigma/Math.sqrt(n);
 // Low-order broad candidates: fixed broad scale, and local contrast ratio for width.
 // This is a local shape estimate, not a mixture amplitude fit.
 for(let i of maxima(a[3][0])){
  if(!rawMax.some(j=>Math.abs(i-j)<=6))continue;
  if(a[3][0][i]<4.0*se||b[3][0][i]<4.0*se)continue;
  let w=widthRatio(3,0,1,a[3][1][i]/a[3][0][i]);if(w<.65)continue;cands.push({c:X[i],w,score:a[3][0][i]/se,kind:"broad",i});
 }
 // For a resolved narrow peak, the same local tests apply without subtracting anything.
 for(let s of [0,1,2])for(let i of maxima(a[s][method==="curvature"?0:1])){
  let ord=method==="curvature"?0:1,hi=ord+1;
  if(method==="raw_peak"&&!rawMax.some(j=>Math.abs(i-j)<=2))continue;
  if(a[s][ord][i]<4.0*se||b[s][ord][i]<4.0*se)continue;
  let w=widthRatio(s,ord,hi,a[s][hi][i]/a[s][ord][i]);if(w<.3||w>.8)continue;
  if(method==="shard"||method==="phase_shard"){
   if(a[s][2][i]<1.5*se||b[s][2][i]<1.5*se)continue;
   if(s>0&&!maxima(a[s-1][1]).some(j=>Math.abs(i-j)<=3))continue;
  }
  if(method==="phase_shard"){
    // A real narrow component should keep the same local phase at different
    // contrast orders and adjacent scales. Reject many transform side lobes.
    if(!maxima(a[s][2]).some(j=>Math.abs(i-j)<=1))continue;
    if(cands.some(t=>t.kind==="broad"&&Math.abs(t.c-X[i])<.55))continue;
    if(s>0){let js=maxima(a[s-1][1]).filter(j=>Math.abs(i-j)<=2);if(!js.some(j=>a[s-1][1][j]>0&&Math.abs(widthRatio(s-1,1,2,a[s-1][2][j]/a[s-1][1][j])-w)<=.15))continue;}
  }
  cands.push({c:X[i],w,score:a[s][ord][i]/se,kind:"narrow",i});
 }
 // Deduplicate nearby local hypotheses, not overlapping support. Keep the highest score.
 let out=[];for(let t of cands.sort((a,b)=>b.score-a.score)){if(!out.some(u=>Math.abs(u.c-t.c)<.45))out.push(t)}
 return out;
}
function fit(y,atoms){let mu=mean(y),p=new Float64Array(L).fill(mu),ys=y.map(x=>x-mu),hs=atoms.map(t=>{let h=X.map(x=>g(x,t.c,t.w)),m=mean(h);return h.map(x=>x-m)}),w=new Float64Array(hs.length),r=ys.slice();for(let it=0;it<250;it++){let max=0;for(let j=0;j<hs.length;j++){let h=hs[j],a=Math.max(0,w[j]+dot(h,r)/dot(h,h)),d=a-w[j];max=Math.max(max,Math.abs(d));w[j]=a;for(let i=0;i<L;i++)r[i]-=d*h[i]}if(max<1e-9)break}return {w,p:y.map((x,i)=>x-r[i])}}
function match(atoms,truth){let best=0,weak=0;function rec(i,used,n,k){if(i===truth.length){if(n>best||n===best&&k>weak){best=n;weak=k}return}rec(i+1,used,n,k);for(let j=0;j<atoms.length;j++)if(!used.includes(j)&&Math.abs(atoms[j].c-truth[i].c)<.4&&Math.abs(Math.log(atoms[j].w/truth[i].w))<.55)rec(i+1,[...used,j],n+1,k+(i>0))}rec(0,[],0,0);return {best,weak}}
let rows=[];
for(let seed=0;seed<seeds;seed++)for(let task of ["null","asym","shoulder","weak","triple","resolved"]){
 let r=rng(9819+(seed+32)*179),c=(r()-.5)*.4,w=1.15+(r()-.5)*.24,sgn=r()<.5?-1:1,truth=[{c,w,a:1}];
 if(!["null","asym"].includes(task))truth.push({c:c+sgn*(task==="resolved"?2.9:1.15),w:.48+(r()-.5)*.12,a:task==="weak"?.12:.28});if(task==="triple")truth.push({c:c-sgn*1.05,w:.42+(r()-.5)*.1,a:.17});
 let y0=X.map(x=>.1+truth.reduce((s,t)=>s+t.a*g(x,t.c,task==="asym"?t.w*(x<t.c?.82:1.18):t.w),0)),np=maxima(y0).length,a=new Float64Array(L),b=new Float64Array(L),wt=new Float64Array(L);
 for(let n=1;n<=4096;n++){for(let i=0;i<L;i++){a[i]+=y0[i]+sigma*normal(r);b[i]+=y0[i]+sigma*normal(r);wt[i]+=y0[i]+sigma*normal(r)}if(![256,1024,4096].includes(n))continue;
 let y=a.map(x=>x/n),v=b.map(x=>x/n),z=wt.map(x=>x/n);
 for(let method of ["raw_peak","local_contrast","shard","phase_shard","oracle"]){let atoms=method==="oracle"?truth:detect(y,v,n,method),m=match(atoms,truth),q=fit(z,atoms),e=q.p.map((x,i)=>x-y0[i]);rows.push({seed:seed+32,task,n,method,features:atoms.length,matched:m.best,weak_matched:m.weak,false_features:atoms.length-m.best,exact:+(m.best===truth.length&&atoms.length===truth.length),mse:dot(e,e)/L,peaks:np});}
 }
}
return rows}
const rows=experiment(Number(process.argv[2]||32));const keys=Object.keys(rows[0]);console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
