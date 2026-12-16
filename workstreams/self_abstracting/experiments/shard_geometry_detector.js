// Geometry-conditioned original-signal shoulder proposals.
// No component weights are fitted here. The broad-template nuisance projection
// is a linear contrast (equivalent to removing the nuisance subspace), not a
// sequential fit of the dominant component's amplitude.
const detector=require("./shard_apriori_detector");
const L=121,X=Float64Array.from({length:L},(_,i)=>(i-60)*.1),sigma=.8;
const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s},norm=a=>Math.sqrt(dot(a,a)),g=(x,c,w)=>Math.exp(-.5*((x-c)/w)**2);
function project(v,b){let q=v.slice();for(let u of b){let a=dot(q,u);for(let i=0;i<q.length;i++)q[i]-=a*u[i]}return q}
function orth(vs){let b=[];for(let v of vs){let q=project(project(v,b),b),n=norm(q);if(n>1e-8)b.push(q.map(x=>x/n))}return b}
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

function detectGeometryFeatures(discovery,confirmation,{standardError,method="union"}={}){
 if(!discovery||!confirmation||discovery.length!==L||confirmation.length!==L||!Array.from(discovery).every(Number.isFinite)||!Array.from(confirmation).every(Number.isFinite))throw Error("Expected two finite 121-bin profiles");
 if(!(standardError>0)||!Number.isFinite(standardError))throw Error("Positive common standardError required");
 if(!["union","interior","direct2","direct4","direct_asym"].includes(method))throw Error("Unknown geometry detector");
 const y=Float64Array.from(discovery),v=Float64Array.from(confirmation),n=(sigma/standardError)**2;
 return method.startsWith("direct")?detect(y,v,n,method):combined(y,v,n,method);
}
module.exports={detectGeometryFeatures};
