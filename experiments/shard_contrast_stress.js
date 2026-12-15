// Joint contrast detection: whiten overlapping filters, optionally null broad geometry; no mixture fit.
function experiment(detector,seeds=40){
const L=121,dx=.1,X=Float64Array.from({length:L},(_,i)=>(i-60)*dx),sigma=.8;
const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s},norm=a=>Math.sqrt(dot(a,a)),g=(x,c,w)=>Math.exp(-.5*((x-c)/w)**2);
function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
function project(v,b){let q=v.slice();for(let u of b){let a=dot(q,u);for(let i=0;i<q.length;i++)q[i]-=a*u[i]}return q}
function orth(vs){let b=[];for(let v of vs){let q=project(project(v,b),b),n=norm(q);if(n>1e-8)b.push(q.map(x=>x/n))}return b}
function localBank(c){let start=Math.max(0,c-22),end=Math.min(L-1,c+22),x=X.slice(start,end+1),u=x.map(t=>(t-X[c])/2.2),poly=orth([0,1,2,3].map(d=>u.map(t=>t**d)));
let raw=[];for(let s of [.35,.5,.7,1])for(let degree of [3,5]){let h=Math.floor(2.75*s/dx),ix=Array.from(x.keys()).filter(i=>Math.abs(i+start-c)<=h),p=orth(Array.from({length:degree+1},(_,d)=>Float64Array.from(ix,i=>u[i]**d))),q=project(Float64Array.from(ix,i=>g(x[i],X[c],s)),p),v=new Float64Array(x.length);ix.forEach((j,i)=>v[j]=q[i]);raw.push(project(v,poly))}
let basis=orth(raw),templates=[.35,.45,.55,.65,.75].map(w=>({w,h:x.map(t=>g(t,X[c],w))}));return {start,end,x,basis,templates,poly}}
const banks=Array.from({length:L},(_,i)=>i>=18&&i<L-18?localBank(i):null);
function coordinates(b,v){return Float64Array.from(b,u=>dot(u,v))}

function detect(y,v,n,mode){
 let broad=detector.detectFeatures(y,v,{standardError:sigma/Math.sqrt(n),method:"raw_peak"}).filter(t=>t.kind==="broad"),out=broad.slice(),se=sigma/Math.sqrt(n);
 // Fixed shape-contrast bank: no estimated mixture weights, no signal subtraction.
 // Broad geometries are proposed by local detector; derivatives span changes to
 // broad height/center/width. Use raw samples rather than compressed contrast bank.
 let nuisance=[X.map(x=>1)];
 for(let t of broad){let u=X.map(x=>(x-t.c)/t.w),h=u.map(x=>Math.exp(-.5*x*x));
 for(let d=0;d<=(mode==="direct2"?2:mode==="direct4"?4:6);d++)nuisance.push(h.map((v,i)=>v*u[i]**d));
 if(mode==="direct_asym")nuisance.push(h.map((v,i)=>v*u[i]*Math.abs(u[i])));
 }
 let B=orth(nuisance),yy=project(y,B),vv=project(v,B),scores=new Float64Array(L).fill(-Infinity),cv=new Float64Array(L),ww=new Float64Array(L);
 for(let c=20;c<L-20;c++)for(let w of [.35,.4,.45,.5,.55,.6,.7,.8]){
  let h=project(X.map(x=>g(x,X[c],w)),B),nn=norm(h);if(nn<.1)continue;let z=dot(h,yy)/nn/se,zv=dot(h,vv)/nn/se;
  if(z>scores[c]){scores[c]=z;cv[c]=zv;ww[c]=w}
 }
 let cand=[];for(let i=21;i<L-21;i++)if(scores[i]>scores[i-1]&&scores[i]>=scores[i+1]&&scores[i]>3.5&&cv[i]>2.5&&!broad.some(t=>Math.abs(t.c-X[i])<.45))cand.push({c:X[i],w:ww[i],score:scores[i],kind:"narrow"});
 for(let t of cand.sort((a,b)=>b.score-a.score))if(!out.some(u=>Math.abs(u.c-t.c)<.45))out.push(t);return out;
}

function combined(y,v,n,method){
 let local=detector.detectFeatures(y,v,{standardError:sigma/Math.sqrt(n),method:"phase_shard"}),direct=detect(y,v,n,"direct2"),out=direct.filter(t=>t.kind==="broad");
 for(let t of direct.filter(t=>t.kind==="narrow"&&t.w<.75)){
 if(!out.some(u=>Math.abs(u.c-t.c)<.45))out.push(t);
 }
 if(method==="union")for(let t of local.filter(t=>t.kind==="narrow"))if(!out.some(u=>Math.abs(u.c-t.c)<.45))out.push(t);
 return out;
}
function match(a,t){let best=0,minor=0;function rec(i,used,n,k){if(i===t.length){if(n>best||n===best&&k>minor){best=n;minor=k}return}rec(i+1,used,n,k);for(let j=0;j<a.length;j++)if(!used.includes(j)&&Math.abs(a[j].c-t[i].c)<.4&&Math.abs(Math.log(a[j].w/t[i].w))<.55)rec(i+1,[...used,j],n+1,k+(i>0))}rec(0,[],0,0);return {best,minor}}
let rows=[];
for(let seed=0;seed<seeds;seed++)for(let task of ["broad_null","broad_weak","wide_minor","equal_width","tail_null","asym","smooth_skew"]){
let r=rng(77413+(seed+96)*179),c=(r()-.5)*.4,w=task.startsWith("broad")?.85+.75*r():1.15+(r()-.5)*.24,sgn=r()<.5?-1:1,t=task==="flat"?[]:[{c,w,a:1}];
if(["broad_weak","wide_minor","equal_width"].includes(task))t.push({c:c+sgn*(task==="equal_width"?1.5:1.15),w:task==="wide_minor"?.7+(r()-.5)*.18:task==="equal_width"?w:.48+(r()-.5)*.12,a:task==="broad_weak"?.12:.28});
let truth=X.map(x=>.1+t.reduce((s,u)=>s+u.a*(task==="tail_null"?Math.pow(1+((x-u.c)/u.w)**2/4,-2):task==="smooth_skew"?g(x,u.c,u.w)*(1+.25*Math.tanh((x-u.c)/.6)):g(x,u.c,task==="asym"?u.w*(x<u.c?.82:1.18):u.w)),0)),a=new Float64Array(L),b=new Float64Array(L),last=0;
for(let n of [256,1024,4096]){let m=n-last;last=n;for(let i=0;i<L;i++){a[i]+=m*truth[i]+sigma*Math.sqrt(m)*normal(r);b[i]+=m*truth[i]+sigma*Math.sqrt(m)*normal(r)}
let y=a.map(v=>v/n),v=b.map(v=>v/n);
for(let method of ["local_contrast","shard","phase_shard","direct2","interior","union"]){let cat=["interior","union"].includes(method)?combined(y,v,n,method):method.startsWith("direct")?detect(y,v,n,method):detector.detectFeatures(y,v,{standardError:sigma/Math.sqrt(n),method}),q=match(cat,t);rows.push({seed:seed+96,task,n,method,count:cat.length,matched:q.best,minor:q.minor,false:cat.length-q.best,exact:+(q.best===t.length&&cat.length===t.length)});}
}}
return rows;
}
const rows=experiment(require("./shard_apriori_detector"),Number(process.argv[2]||32));const keys=Object.keys(rows[0]);console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
