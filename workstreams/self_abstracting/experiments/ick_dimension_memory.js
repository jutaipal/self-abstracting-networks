// Node.js. node experiments/ick_dimension_memory.js
// Writes two TSV files under results/.
function experiment(){
const N=128,ids=Array.from({length:N},(_,i)=>i),bit=(c,i)=>(c>>i)&1;
function rng(s){return ()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)+.5)/4294967296}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
const med=a=>{let b=a.slice().sort((x,y)=>x-y);return (b[(b.length-1)>>1]+b[b.length>>1])/2};
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const hub=e=>Math.abs(e)<=.6?.5*e*e:.6*(Math.abs(e)-.3);
const low=[{name:"global",v:ids.map(()=>0),bits:0}];
for(let i=0;i<7;i++)low.push({name:`b${i}`,v:ids.map(c=>bit(c,i)),bits:4});
for(let i=0;i<7;i++)for(let j=i+1;j<7;j++){
 low.push({name:`xor${i}${j}`,v:ids.map(c=>bit(c,i)^bit(c,j)),bits:7});
 for(let k=0;k<7;k++)if(k!==i&&k!==j)low.push({name:`xor${i}${j}&b${k}`,v:ids.map(c=>(bit(c,i)^bit(c,j))*bit(c,k)),bits:11});
}
const a=low.find(m=>m.name==="xor01&b2"),b=low.find(m=>m.name==="xor34&b5");
let dim=[],mem=[];
for(let seed=0;seed<32;seed++){
 const r=rng(1139+seed*179),perm=shuffle(ids,r),tr=perm.slice(0,48),va=perm.slice(48,80),te=perm.slice(80);
 const random=Array.from({length:96},(_,j)=>({name:`random${j}`,v:ids.map(()=>+(r()<.5)),bits:128}));
 // The high-dimensional truth is an arbitrary lookup table, not a short predicate.
 // Its mask is deliberately supplied as a candidate, giving the soft-code model
 // a chance to learn it if evidence genuinely pays the larger description cost.
 for(let task of ["null","systematic","structured","complex"])for(let noise of ["clean","coherent"]){
  const truth=ids.map(c=>task==="systematic"?.85:task==="structured"?(a.v[c]?-1.6:1.6):task==="complex"?(random[0].v[c]?-1.6:1.6):1.6);
  // Context-specific corruption is coherent within context but random across contexts.
  const bias=ids.map(()=>noise==="coherent"&&r()<.32?(r()<.5?-3.2:3.2):0);
  const obs=ids.map(c=>Array.from({length:5},()=>truth[c]+bias[c]+.25*normal(r)));
  const lookup={name:"lookup",bits:128,v:ids.map(c=>tr.includes(c)&&med(obs[c])<0?1:0)};
  const bank=[...low,...random,lookup];
  function candidate(m){
   let ss=[[],[]];for(let c of tr)ss[m.v[c]].push(...obs[c]);
   const co=ss.map(s=>s.length?med(s):0),p=ids.map(c=>co[m.v[c]]);
   const risk=cs=>avg(cs.map(c=>avg(obs[c].map(y=>hub(y-p[c])))));
   return {m,p,train:risk(tr),val:risk(va)};
  }
  let cs=bank.map(candidate);
  for(let method of ["global","unrestricted_train","unrestricted_cv","lowdim_cv","soft_code"]){
   let pool=method==="global"?cs.slice(0,1):method==="lowdim_cv"?cs.filter(q=>q.m.bits<=11):cs;
   const score=q=>method==="unrestricted_train"?q.train:method==="soft_code"?q.val+.045*q.m.bits/va.length:q.val;
   let q=pool.reduce((a,b)=>score(a)<=score(b)?a:b);
   // No further fit on validation: evaluates candidate generation and selection.
   let rmse=cs=>Math.sqrt(avg(cs.map(c=>(q.p[c]-truth[c])**2)));
   dim.push({seed,task,noise,method,held:rmse(te),all:rmse(ids),bits:q.m.bits,split:+(q.m.bits>0),high:+(q.m.bits>11),chosen:q.m.name});
  }
 }
 // Sequential wake phases with limited and changing observations. Hypotheses
 // include intact rule and alternative sign-reversal domains. Same data all methods.
 for(let task of ["stationary","changing"]){
  let rr=rng(3407+seed*399),phases=[];
  for(let t=0;t<30;t++){
   let trueMask=task==="stationary"?a:t<10?a:t<20?b:a;
   let cs=shuffle(ids,rr).slice(0,8),obs=[];
   for(let c of cs)for(let k=0;k<2;k++){
    let y=(trueMask.v[c]?-1.6:1.6)+.45*normal(rr);
    if(rr()<.18)y+=(rr()<.5?-4:4);
    obs.push({c,y});
   }
   phases.push({trueMask,obs});
  }
  for(let method of ["current","inertia","cumulative","decay","ledger"]){
   let costs=low.map(()=>0),prev=0,visited=new Set([0]),wrongReturns=0;
   for(let t=0;t<phases.length;t++){
    const {trueMask,obs}=phases[t],truth=trueMask.v;
    let losses=low.map(m=>avg(obs.map(o=>hub(o.y-(m.v[o.c]?-1.6:1.6)))));
    // Ledger is a discounted cumulative regret per hypothesis. Rejected
    // hypotheses remain candidates; revisiting requires new evidence.
    let min=Math.min(...losses);
    costs=costs.map((v,i)=>(method==="cumulative"?1:method==="decay"||method==="ledger"?.78:0)*v+losses[i]-min);
    let score=i=>costs[i]+.002*low[i].bits+((method==="inertia"||method==="ledger")&&i!==prev?.10:0);
    let j=0;for(let i=1;i<low.length;i++)if(score(i)<score(j)-1e-12)j=i;
    let err=Math.sqrt(avg(ids.map(c=>(3.2*(low[j].v[c]-truth[c]))**2)));
    let wrong=+(err>1e-8),sw=+(j!==prev),ret=+(sw&&wrong&&visited.has(j));wrongReturns+=ret;
    visited.add(j);prev=j;
    mem.push({seed,task,method,phase:t,rmse:err,wrong,sw,wrong_return:ret,chosen:low[j].name,truth:trueMask.name});
   }
  }
 }
}
return {dim,mem};
}
const tab=rows=>{const keys=Object.keys(rows[0]);return keys.join("\t")+"\n"+rows.map(r=>keys.map(k=>typeof r[k]==="number"?Number(r[k].toFixed(6)):r[k]).join("\t")).join("\n")+"\n"};
const {dim,mem}=experiment();
const fs=require('fs');fs.writeFileSync('results/ick_dimension.tsv',tab(dim));fs.writeFileSync('results/ick_memory.tsv',tab(mem));
