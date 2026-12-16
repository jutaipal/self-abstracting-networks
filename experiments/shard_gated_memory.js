// Alternating hard OR gates: conditional evidence memory versus clock-time forgetting.
function experiment(seeds=96){
const T=32,K=64,P=128,B=128,sigma=1.5,decay=.85;
function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
let rows=[];
for(let seed=0;seed<seeds;seed++)for(let task of ["stationary","switch"]){
let r=rng(81131+seed*131),features=Array.from({length:K},(_,j)=>{let a=Math.floor(r()*16),b=(a+1+Math.floor(r()*15))%16;return {a,b,beta:j<T?2.4*(j+1)**(-.65)*(r()<.5?-1:1):0}});
let methods=["cumulative","clock_decay","active_decay","active_ledger"],state=Object.fromEntries(methods.map(m=>[m,Array.from({length:K},()=>({s:0,q:0,v:0,s2:0,q2:0,v2:0,keep:false,ever:false}))]));
for(let p=0;p<P;p++){
let c=p%16,actual=features.map((f,j)=>f.beta*(task==="switch"&&p>=64&&j>=16&&j<T?-1:1)),active=features.map((f,j)=>j<4||c===f.a||c===f.b),d=features.map(()=>.5+r()),y=actual.map((v,j)=>d[j]*v+sigma/Math.sqrt(B)*normal(r)),z=actual.map((v,j)=>d[j]*v+sigma/Math.sqrt(B)*normal(r));
for(let m of methods){
let s=state[m],pred=s.map(t=>t.keep&&t.q>0?t.s/t.q:0),reactivation=0,rc=0;
for(let j=0;j<K;j++){
if(j>=4&&j<T&&active[j]){reactivation+=(pred[j]-actual[j])**2;rc++}
let t=s[j],f=m==="clock_decay"?decay:(m==="active_decay"||m==="active_ledger")&&active[j]?decay:1;
t.s*=f;t.q*=f;t.v*=f*f;t.s2*=f;t.q2*=f;t.v2*=f*f;
if(active[j]){let w=B*d[j]*d[j];t.s+=B*d[j]*y[j];t.q+=w;t.v+=w;t.s2+=B*d[j]*z[j];t.q2+=w;t.v2+=w}
if(m==="active_ledger"&&!active[j])continue;
let a=t.q>0?t.s/t.q:0,stat=t.v>0?t.s/(sigma*Math.sqrt(t.v)):0,stat2=t.v2>0?Math.sign(stat)*t.s2/(sigma*Math.sqrt(t.v2)):0;
// For clock forgetting, discounted evidence mass is used, treating age as loss
// of confidence; other modes use the same convention and same gates.
if(m==="clock_decay"||m==="active_decay"||m==="active_ledger"){stat=t.q>0?t.s/(sigma*Math.sqrt(t.q)):0;stat2=t.q2>0?Math.sign(stat)*t.s2/(sigma*Math.sqrt(t.q2)):0}
let accept=Math.abs(stat)>3.5&&stat2>2.5;
if(m==="active_ledger"){
// Hysteresis: only reconsider an established feature when it is observed.
// Evidence of a sign reversal starts a fresh candidate rather than retaining
// an obsolete effect indefinitely. Sign changes are not assumed to be known.
if(t.keep&&Math.abs(stat)<1.5&&active[j])t.keep=false;
if(accept)t.keep=true;
}else t.keep=accept;
t.ever=t.ever||t.keep;
}
let hit=s.slice(0,T).filter(t=>t.keep).length,fp=s.slice(T).filter(t=>t.keep).length,dormant=s.slice(0,T).filter((t,j)=>t.keep&&!active[j]).length,forgot=s.slice(0,T).filter(t=>t.ever&&!t.keep).length;
let mse=s.slice(0,T).reduce((a,t,j)=>a+((t.keep&&t.q?t.s/t.q:0)-actual[j])**2,0)/T;
rows.push({seed,task,phase:p+1,method:m,hit,fp,dormant,forgot,mse,reactivation:rc?reactivation/rc:0,reactivation_count:rc});
}
}
}
return rows}
const rows=experiment(Number(process.argv[2]||96));const keys=Object.keys(rows[0]);console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
