// Node.js. node experiments/ick_fracture.js > results/ick_fracture.tsv
function experiment(){
const N=64, ids=Array.from({length:N},(_,i)=>i);
function rng(s){return ()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)+.5)/4294967296}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
const hub=e=>Math.abs(e)<=.6?.5*e*e:.6*(Math.abs(e)-.3);
let rows=[];
for(let seed=0;seed<20;seed++)for(let task of ["intact","one_subgroup","mixed_subgroups","scattered"])for(let noise of [0,.18]){
 const r=rng(413+seed*179), perm=ids.slice();
 for(let i=N-1;i>0;i--){let j=Math.floor(r()*(i+1));[perm[i],perm[j]]=[perm[j],perm[i]]}
 const held=new Set(perm.slice(0,16)), seen=ids.filter(c=>!held.has(c));
 const s=ids.map(c=>task==="intact"?1:task==="one_subgroup"?(c>=16&&c<32?0:1):task==="mixed_subgroups"?(c<16?0:c>=48?-1:1):(perm.slice(16,28).includes(c)?0:1));
 // The original global rule is fitted before contradictions arrive.
 let xx=0,xy=0;for(let i=0;i<256;i++){let x=normal(r),y=1.6*x+.2*normal(r);xx+=x*x;xy+=x*y}
 const w=xy/xx;
 function sample(n){let out=ids.map(()=>[]);for(let c of seen)for(let k=0;k<n;k++){let x=normal(r),y=1.6*s[c]*x+.25*normal(r);if(r()<noise)y+=4*(r()<.5?-1:1);out[c].push({x,y})}return out}
 const tr=sample(8),va=sample(8);
 const loss=(c,v,data)=>data[c].reduce((z,o)=>z+hub(o.y-v*o.x),0);
 const total=(p,data)=>ids.reduce((z,c)=>z+loss(c,p[c],data),0);
 // Each terminal node inherits original coefficient, suppresses it, or reverses it.
 // A split removes the parent from the active graph, replacing it by disjoint children.
 // Every retained child shares the frozen coefficient; no continuous fit after the initial wake.
 // Empty subtrees retain inherited rule by default (not evidence of support).
 function tree(lo,hi,pen,kind){
   const cs=ids.slice(lo,hi), n=cs.reduce((a,c)=>a+tr[c].length,0);
   let best=null;
   for(let state of n?[1,0,-1]:[1]){
    let v=state*w, raw=cs.reduce((z,c)=>z+loss(c,v,tr),0);
    // Split has a cost per extra node; non-inherited state costs one additional unit.
    let cost=state===1?0:1;
    let a={score:raw+pen*cost,p:cs.map(()=>v),nodes:1,depth:0,active:state===0?0:1,edits:state===1?0:1,parts:[`${lo}-${hi-1}:${state}`]};
    if(!best||a.score<best.score)best=a;
   }
   if(hi-lo>1&&n&&kind==="split"){
    let mid=(lo+hi)>>1,l=tree(lo,mid,pen,kind),u=tree(mid,hi,pen,kind);
    let a={score:l.score+u.score+pen,p:l.p.concat(u.p),nodes:l.nodes+u.nodes,depth:1+Math.max(l.depth,u.depth),active:l.active+u.active,edits:l.edits+u.edits,parts:l.parts.concat(u.parts)};
    if(a.score<best.score)best=a;
   }
   return best;
 }
 for(let method of ["retain","global_refit","leaf_veto","fracture"]){
  let candidates=[];
  for(let pen of [.25,1,3,8]){
   let q;
   if(method==="retain")q={p:ids.map(()=>w),nodes:1,active:1,edits:0,parts:["0-63:1"]};
   else if(method==="global_refit"){
    let a=w;for(let it=0;it<10;it++){let g=0,h=0;for(let c of seen)for(let o of tr[c]){let e=o.y-a*o.x,b=Math.min(1,.6/Math.max(1e-12,Math.abs(e)));g+=b*o.x*o.y;h+=b*o.x*o.x}a=g/h}
    q={p:ids.map(()=>a),nodes:1,active:1,edits:1,parts:["global_refit"]};
   }else if(method==="leaf_veto"){
    let z=ids.map(c=>tree(c,c+1,pen,"leaf"));q={p:z.map(a=>a.p[0]),nodes:1+z.reduce((v,a)=>v+a.edits,0),active:1,edits:z.reduce((v,a)=>v+a.edits,0),parts:z.filter(a=>a.edits).flatMap(a=>a.parts)}
   }else q=tree(0,N,pen,"split");
   candidates.push({...q,val:total(q.p,va),pen});
  }
  let q=candidates.reduce((a,b)=>a.val<=b.val?a:b);
  let err=cs=>Math.sqrt(avg(cs.map(c=>(q.p[c]-1.6*s[c])**2)));
  let changed=ids.filter(c=>s[c]!==1),unchanged=ids.filter(c=>s[c]===1);
  rows.push({seed,task,noise,method,held:err([...held]),all:err(ids),changed:changed.length?err(changed):null,unchanged:err(unchanged),nodes:q.nodes,edits:q.edits,parts:q.parts.join(";")});
 }
}
return rows;
}
const rows=experiment(),keys=Object.keys(rows[0]),fmt=r=>keys.map(k=>r[k]===null?"nan":typeof r[k]==="number"?Number(r[k].toFixed(6)):r[k]).join("\t");
console.log(keys.join('\t')+'\n'+rows.map(fmt).join('\n'));
