// Node.js. Run: node experiments/ick_break_generalization.js > results/ick_break_generalization.tsv
function experiment(){
const C=64, D=3, ids=Array.from({length:C},(_,i)=>i), bit=(c,k)=>(c>>k)&1;
function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return (s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
const shuffle=(a,r)=>{a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
const masks=[],seen=new Set();
function add(name,fn,cost){let cs=ids.filter(fn),key=cs.join(",");if(cs.length&&!seen.has(key)){seen.add(key);masks.push({name,cs,cost})}}
add("all",()=>true,1);
for(let i=0;i<6;i++)for(let v=0;v<2;v++)add(`b${i}=${v}`,c=>bit(c,i)===v,4);
for(let i=0;i<6;i++)for(let j=i+1;j<6;j++){
 for(let v=0;v<2;v++)add(`xor${i}${j}=${v}`,c=>(bit(c,i)^bit(c,j))===v,7);
 add(`and${i}${j}`,c=>bit(c,i)&&bit(c,j),7);
 for(let k=0;k<6;k++)if(k!==i&&k!==j)add(`xor${i}${j}&b${k}`,c=>(bit(c,i)^bit(c,j))&&bit(c,k),10);
}
for(let c of ids)add(`local${c}`,i=>i===c,8);
const huber=e=>Math.abs(e)<=.8?.5*e*e:.8*(Math.abs(e)-.4);
const predict=(w,o)=>w[3*o.c]*o.x[0]+w[3*o.c+1]*o.x[1]+w[3*o.c+2]*o.x[2];
const loss=(w,data)=>avg(data.map(o=>huber(o.y-predict(w,o))));
function solve(A,b){
 A=A.map((row,i)=>[...row,b[i]]);
 for(let i=0;i<D;i++){let p=i;for(let j=i+1;j<D;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];let q=A[i][i];if(Math.abs(q)<1e-10)return [0,0,0];for(let j=i;j<=D;j++)A[i][j]/=q;for(let k=0;k<D;k++)if(k!==i){let q=A[k][i];for(let j=i;j<=D;j++)A[k][j]-=q*A[i][j]}}
 return A.map(row=>row[D]);
}
function fitBase(data){
 let G=Array.from({length:D},()=>Array(D).fill(0)),h=Array(D).fill(0);
 for(let o of data)for(let i=0;i<D;i++){h[i]+=o.x[i]*o.y;for(let j=0;j<D;j++)G[i][j]+=o.x[i]*o.x[j]}
 for(let i=0;i<D;i++)G[i][i]+=.001;
 return solve(G,h);
}
function fit(base,tr,va,method){
 const init=ids.flatMap(()=>base), metric=w=>loss(w,va);
 let best={w:init.slice(),val:metric(init),cost:0,steps:0,veto:0,reverse:0,trace:"none"};
 function record(w,cost,steps,veto,reverse,trace){let val=metric(w);if(val<best.val-1e-10)best={w:w.slice(),val,cost,steps,veto,reverse,trace:trace.join(";")}}
 if(method==="retain")return best;
 if(method==="global_reverse"){
   let g=Array(D).fill(0),scale=Array(D).fill(0);
   for(let o of tr){let e=o.y-predict(init,o),a=Math.abs(e)>1.2?-.25:1;for(let j=0;j<D;j++){g[j]+=a*e*o.x[j];scale[j]+=o.x[j]**2}}
   for(let eta of [.125,.25,.5,1,2]){let w=ids.flatMap(()=>base.map((b,j)=>b+eta*g[j]/scale[j]));record(w,18,1,0,0,["signed_global"])}
   return best;
 }
 for(let lam of [.025,.12,.5]){
 let w=init.slice(),cost=0,veto=0,reverse=0,trace=[];
 for(let step=1;step<=8;step++){
 // IRLS local quadratic approximation to the same Huber objective for every method.
 let h=new Float64Array(C*D),g=new Float64Array(C*D);
 for(let o of tr){let e=o.y-predict(w,o),a=Math.min(1,.8/Math.max(1e-12,Math.abs(e)));for(let j=0;j<D;j++){let i=3*o.c+j;h[i]+=a*e*o.x[j];g[i]+=a*o.x[j]**2}}
 let candidates=[];
 for(let m of (method==="global" ? masks.slice(0,1):masks))for(let j=0;j<D;j++){
 let H=0,G=0;
 for(let c of m.cs){let i=3*c+j;H+=h[i];G+=g[i]}
 if(G<1e-8)continue;
 let a=H/G,fee=m.cost+(method==="additive_cheap"?1:6);
 candidates.push({m,j,a,mode:0,fee,score:H*a-.5*G*a*a-lam*fee});
 if(method==="ick"&&j<2)for(let mode of [1,2]){
 let score=0,weight=0;for(let c of m.cs){let i=3*c+j,b=-mode*w[i];score+=h[i]*b-.5*g[i]*b*b;weight+=Math.abs(b)*g[i]}
 if(weight>1e-8)candidates.push({m,j,a:0,mode,fee:m.cost+1,score:score-lam*(m.cost+1)})
 }
 }
 candidates.sort((a,b)=>b.score-a.score);
 let selected=null,old=loss(w,tr);
 for(let p of candidates.slice(0,6)){if(p.score<=0)continue;let z=w.slice();for(let c of p.m.cs){let i=3*c+p.j;z[i]+=p.mode?-p.mode*w[i]:p.a}let gain=(old-loss(z,tr))*tr.length-lam*p.fee;if(gain>0&&(!selected||gain>selected.gain))selected={...p,z,gain}}
 if(!selected)break;
 let p=selected;w=p.z;cost+=p.fee;veto+=+(p.mode===1);reverse+=+(p.mode===2);trace.push(`${p.mode===1?"veto":p.mode===2?"reverse":"add"}:${p.j}:${p.m.name}`);
 record(w,cost,step,veto,reverse,trace);
 }
 }
 return best;
}
let rows=[];
for(let seed=0;seed<12;seed++)for(let task of ["null","veto","reverse","attenuate","novel"])for(let noise of ["clean","corrupt"]){
 const r=rng(1829+seed*1079),held=shuffle(ids,r).slice(0,20),train=ids.filter(c=>!held.includes(c));
 const group=c=>(bit(c,0)^bit(c,1))&&bit(c,2);
 const changed=held.filter(group),unchanged=held.filter(c=>!group(c));
 const local=task==="null"?[]:shuffle(train.filter(c=>!group(c)),r).slice(0,2);
 const truth=ids.flatMap(c=>[1.6*(group(c)?({null:1,veto:0,reverse:-1,attenuate:.4,novel:1}[task]):1),-.9,(task==="novel"&&group(c)?1.4:0)+(local.includes(c)?1.5:0)]);
 function data(n,initial){let out=[];for(let c of train)for(let k=0;k<n;k++){let x=Array.from({length:3},()=>normal(r)),y=x.reduce((s,v,j)=>s+v*(initial?[1.6,-.9,0][j]:truth[3*c+j]),0)+.25*normal(r);if(!initial&&noise==="corrupt"&&r()<.18)y+=4*(r()<.5?-1:1);out.push({c,x,y})}return out}
 const base=fitBase(data(16,true)),tr=data(8,false),va=data(8,false);
 for(let method of ["retain","global","global_reverse","additive","additive_cheap","ick"]){
 let q=fit(base,tr,va,method);
 const err=cs=>Math.sqrt(avg(cs.map(c=>[0,1,2].reduce((s,j)=>s+(q.w[3*c+j]-truth[3*c+j])**2,0))));
 rows.push({seed,task,noise,method,held:err(held),changed:err(changed),unchanged:err(unchanged),local:local.length?err(local):null,cost:q.cost,steps:q.steps,veto:q.veto,reverse:q.reverse,val:q.val,trace:q.trace});
 }
}
return rows;
}
const rows=experiment(),keys=["seed","task","noise","method","held","changed","unchanged","local","cost","steps","veto","reverse","val","trace"];
const serialize=r=>keys.map(k=>r[k]===null?"nan":typeof r[k]==="number"?Number(r[k].toFixed(6)):r[k]).join("\t");
console.log(keys.join('\t')+'\n'+rows.map(serialize).join('\n'));
