'use strict';
// Reproduce: node experiment.js > result.json
function benchmark(){
 const D=24,T=12,N=1800,B=[1.5,1.2],eps=.65,methods=['frozen','greedy','permanent','corrected_reset','equivalence','context_ledger','global_blacklist','context_revalidate','margin_revalidate','joint_shrink'];
 function rng(seed){let x=seed>>>0;return ()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return (x+.5)/4294967296}}
 function normal(r){return Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r())}
 const rows=[],trace=[];
 for(const alpha of [0,1.3,2])for(const kind of ['edits','clean'])for(let seed=80400;seed<80460;seed++){
  const r=rng(seed),p=Array.from({length:D},(_,j)=>(j+1)**(-alpha));let ps=p.reduce((a,b)=>a+b);p.forEach((x,j)=>p[j]=x/ps);
  const base=p.map((_,j)=>j<12?3:0),delta=p.map(()=>0);
  if(kind==='edits')for(const [j,d] of [[4,-1.5],[8,-3],[10,-1.5],[13,3],[17,1.5],[21,3]])delta[j]=d;
  const m=[p.map(()=>1.6*r()-.8),p.map(()=>1.6*r()-.8)];
  for(const j of [4,10]){m[0][j]=.6;m[1][j]=.5}
  for(const j of [2,6,14,19]){m[0][j]=.8;m[1][j]=0}
  for(const j of [3,7,15,20]){m[0][j]=0;m[1][j]=.8}
  const means=base.map((x,j)=>x+delta[j]+B[0]*m[0][j]+B[1]*m[1][j]);
  const n=p.map(x=>Math.max(4,Math.round(N*x))),info=B.map((_,l)=>n.reduce((a,k,j)=>a+k*(1-m[l][j]**2),0));
  const sum=p.map(()=>0), sb=[0,0];
  const state=Object.fromEntries(methods.map(k=>[k,{active:p.map(()=>false),blocked:new Set(),last:new Set(),changes:0,off:0,react:0,ever:p.map(()=>false),attempts:0,skips:0,within:0}]));
  for(let t=0;t<T;t++){
   const stage=Math.floor(t/4),c=t+1;
   for(let j=0;j<D;j++)sum[j]+=means[j]+normal(r)/Math.sqrt(n[j]);
   for(let l=0;l<2;l++)sb[l]+=B[l]+normal(r)/Math.sqrt(info[l]);
   const bh=sb.map(x=>x/c);
   const est=base.map((a,j)=>sum[j]/c-a-m.slice(0,stage).reduce((s,v,l)=>s+v[j]*bh[l],0));
   const se=p.map((_,j)=>Math.sqrt(1/(c*n[j])+m.slice(0,stage).reduce((s,v,l)=>s+v[j]**2/(c*info[l]),0)));
   const z=Math.sqrt(2*Math.log(2*D*T/.05));
   const rv=rng(seed+100000+t*13+Math.round(alpha*1000));
   const val=means.map((mu,j)=>mu+normal(rv)/Math.sqrt(n[j]));
   const vb=B.map((b,l)=>b+normal(rv)/Math.sqrt(info[l]));
   const ve=base.map((a,j)=>val[j]-a-m.slice(0,stage).reduce((v,q,l)=>v+q[j]*vb[l],0));
   const tau=[.01,.05,.2,1,4,16,100].reduce((best,x)=>{
      const score=u=>p.reduce((v,w,j)=>v+w*(est[j]*u/(u+se[j]**2)-ve[j])**2,0);
      return score(x)<score(best)?x:best;
   },.01);
   for(const method of methods){
    const s=state[method];const prev=s.active.slice();
    if(t%4===0){s.last.clear();if(method.endsWith('_revalidate'))s.active.fill(false)}
    for(let j=0;j<D;j++){
     const hit=Math.abs(est[j])-(method==='greedy'?1.96:z)*se[j]>(method==='margin_revalidate'?eps:0);
     const eq=Math.abs(est[j])+z*se[j]<eps;
     if(method==='frozen'||method==='joint_shrink')continue;
     if(method==='permanent'){s.active[j] ||=hit;continue}
     if(method==='greedy'||method==='corrected_reset'){s.active[j]=hit;continue}
     if(method==='context_ledger'||method.endsWith('_revalidate')){
      for(let repeat=0;repeat<3;repeat++){
       const key=stage+':'+t+':'+j;
       if(s.last.has(key)){s.skips++;continue}
       s.last.add(key);s.attempts++;
       if(hit)s.active[j]=true;else if(eq)s.active[j]=false;
      }
     }else if(method==='global_blacklist'){
      if(s.blocked.has(j))continue;
      if(hit)s.active[j]=true;else if(eq){s.active[j]=false;s.blocked.add(j)}
     }else if(method==='equivalence'){
      for(let repeat=0;repeat<3;repeat++){s.attempts++;if(hit)s.active[j]=true;else if(eq)s.active[j]=false}
     }
    }
    for(let j=0;j<D;j++)if(prev[j]!==s.active[j]){
     s.changes++;if(t%4!==0)s.within++;
     if(!s.active[j])s.off++;else{if(s.ever[j])s.react++;s.ever[j]=true}
    }
    if(t%4!==3)continue;
    const pred=est.map((e,j)=>method==='joint_shrink'?e*tau/(tau+se[j]**2):s.active[j]?e:0);
    let risk=0,fp=0,tp=0,struct=0;
    for(let j=0;j<D;j++){
     const meanErr=pred[j]-delta[j]+B.reduce((v,b,l)=>v+((l<stage?bh[l]:0)-b)*m[l][j],0);
     risk+=p[j]*(meanErr**2+B.reduce((v,b,l)=>v+((l<stage?bh[l]:0)-b)**2*(1-m[l][j]**2),0));
     if(s.active[j]){struct++;if(delta[j]===0)fp++;else tp++}
    }
    rows.push({alpha,kind,seed,stage,method,risk,fp:method==='joint_shrink'?null:fp,tp:method==='joint_shrink'?null:tp,active:method==='joint_shrink'?null:struct,changes:s.changes,within:s.within,reversals:s.off,reactivations:s.react,attempts:s.attempts,skips:s.skips});
   }
   if(seed===80400&&alpha===1.3&&kind==='edits')trace.push({t,stage,est:est.slice(),se:se.slice(),active:Object.fromEntries(methods.map(k=>[k,state[k].active.map(Number)]))});
  }
 }
 const keys=['risk','fp','tp','active','changes','within','reversals','reactivations','attempts','skips'];
 const groups={};for(const a of rows){const k=[a.alpha,a.kind,a.stage,a.method].join('|');(groups[k]??=[]).push(a)}
 const summary=Object.entries(groups).map(([k,v])=>{let [alpha,kind,stage,method]=k.split('|');return {alpha:+alpha,kind,stage:+stage,method,...Object.fromEntries(keys.map(x=>[x,v[0][x]===null?null:v.reduce((s,a)=>s+a[x],0)/v.length]))}});
 return {rows,summary,trace};
}
console.log(JSON.stringify(benchmark()));
