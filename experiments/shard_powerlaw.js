// Balanced Walsh design, exact Gaussian sufficient-statistic simulation. Node.js.
function experiment(seeds=128){
 const D=6,K=(1<<D)-1,B=64,P=256,sigma=2,alpha=.8,checks=[1,4,16,64,256],z=Math.sqrt(2*Math.log(2*K*checks.length/.05));
 function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return (s+.5)/4294967296}}
 const norm=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
 function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 const zero=()=>new Float64Array(K);
 const methods=["cumulative","window4","fresh_gate","lasso","lasso_refit","dense"];
 let rows=[];
 for(let seed=0;seed<seeds;seed++)for(let task of ["power","null"])for(let nuisance of [0,.8]){
  const r=rng(1729+seed*137),order=shuffle(Array.from({length:K},(_,i)=>i),r),t=zero();
  if(task==="power")for(let j=0;j<32;j++)t[order[j]]=1.2*(j+1)**(-alpha)*(r()<.5?-1:1);
  const a=zero(),v=zero(),win=zero(),history=[],greedy=new Set(),ever=Object.fromEntries(methods.map(m=>[m,new Set()]));
  function sample(){let x=t.map(w=>w+sigma/Math.sqrt(B)*norm(r));if(nuisance)x[Math.floor(r()*K)]+=nuisance*(r()<.5?-1:1);return x}
  for(let phase=1;phase<=P;phase++){
   let x=sample(),y=sample();history.push(x);for(let i=0;i<K;i++){a[i]+=x[i];v[i]+=y[i];win[i]+=x[i]-(history.length>4?history[history.length-5][i]:0)}
   let mu=a.map(w=>w/phase),val=v.map(w=>w/phase),se=sigma/Math.sqrt(B*phase),j=-1;
   for(let i=0;i<K;i++)if(!greedy.has(i)&&(j<0||Math.abs(mu[i])>Math.abs(mu[j])))j=i;
   if(j>=0&&Math.sign(mu[j])*y[j]>.5*Math.abs(mu[j])+1.5*sigma/Math.sqrt(B))greedy.add(j);
   if(!checks.includes(phase))continue;
   let models={cumulative:mu.map(w=>Math.abs(w)>z*se?w:0),window4:win.map(w=>{let n=Math.min(phase,4),m=w/n;return Math.abs(m)>z*sigma/Math.sqrt(B*n)?m:0}),fresh_gate:mu.map((w,i)=>greedy.has(i)?w:0),dense:mu};
   let best=Infinity,best2=Infinity;
   for(let k of [0,.5,1,1.5,2,2.5,3,4,5,6,8,Infinity]){
    let soft=mu.map(w=>Math.sign(w)*Math.max(0,Math.abs(w)-k*se)),refit=mu.map((w,i)=>soft[i]!==0?w:0);
    for(let [name,m] of [["lasso",soft],["lasso_refit",refit]]){let score=m.reduce((s,w,i)=>s+(w-val[i])**2,0);if(name==="lasso"&&score<best){best=score;models[name]=m}if(name==="lasso_refit"&&score<best2){best2=score;models[name]=m}}
   }
   for(let method of methods){let m=models[method],now=new Set(Array.from(m.keys()).filter(i=>m[i]!==0)),past=ever[method];for(let i of now)past.add(i);let truth=order.slice(0,task==="power"?32:0),hits=truth.filter(i=>now.has(i)).length,fp=[...now].filter(i=>t[i]===0).length;
    rows.push({seed,task,nuisance,phase,method,mse:m.reduce((s,w,i)=>s+(w-t[i])**2,0),hits,fp,forgotten:truth.filter(i=>past.has(i)&&!now.has(i)).length,r1_4:truth.slice(0,4).filter(i=>now.has(i)).length,r5_8:truth.slice(4,8).filter(i=>now.has(i)).length,r9_16:truth.slice(8,16).filter(i=>now.has(i)).length,r17_32:truth.slice(16,32).filter(i=>now.has(i)).length});
   }
  }
 }
 return {rows,z};
}
const {rows}=experiment(Number(process.argv[2]||128));const keys=Object.keys(rows[0]);console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
