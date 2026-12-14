// Node.js, no dependencies. node experiments/ick_context_gate.js > results/ick_context_gate.tsv
function experiment(){
const N=64,ids=Array.from({length:N},(_,i)=>i),bit=(c,i)=>(c>>i)&1;
function rng(s){return ()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)+.5)/4294967296}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
const hub=e=>Math.abs(e)<=.6?.5*e*e:.6*(Math.abs(e)-.3);
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const logical=[];
for(let i=0;i<6;i++)logical.push({name:`bit${i}`,v:ids.map(c=>bit(c,i))});
for(let i=0;i<6;i++)for(let j=i+1;j<6;j++)logical.push({name:`xor${i}${j}`,v:ids.map(c=>bit(c,i)^bit(c,j))});
const fixed=logical.slice(0,6);
function fit(tr,va,w,bank,method,prior){
 const costs=ids.map(c=>[-1,0,1].map(s=>tr[c].reduce((z,o)=>z+hub(o.y-w*s*o.x),0)));
 const n=tr.map(a=>a.length),states=[1,0,-1];
 function train(pen){
  // Encodes a split (predicate identity + node marker) and local edit (context + state).
  const splitFee=1+Math.log2(Math.max(2,bank.length)),localFee=8;
  const local=["hybrid","local","random","fixed_hybrid","no_merge"].includes(method);
  function leaf(cs){
   let best=null;
   for(let s of states){
    if(s!==1&&!cs.some(c=>n[c]))continue;
    let score=0,edits=[];
    for(let c of cs){
     let a=costs[c][s+1],bestA=a,t=s;
     if(local&&n[c])for(let u of states)if(u!==s&&costs[c][u+1]+pen*localFee<bestA){bestA=costs[c][u+1]+pen*localFee;t=u}
     score+=bestA;if(t!==s)edits.push([c,t]);
    }
    score+=pen*(s===1?0:2);
    let q={cs,s,edits,score,leaves:1,splits:0,depth:0,code:(s===1?0:2)+localFee*edits.length};
    if(!best||q.score<best.score)best=q;
   }
   return best;
  }
  function split(cs,p){return [cs.filter(c=>!p.v[c]),cs.filter(c=>p.v[c])]}
  function combine(cs,p,a,b){return {cs,p,a,b,score:a.score+b.score+pen*splitFee,leaves:a.leaves+b.leaves,splits:1+a.splits+b.splits,depth:1+Math.max(a.depth,b.depth),code:a.code+b.code+splitFee}}
  // Beam of top 3 one-step splits, recurse depth <= 3. No exhaustive global optimality.
  function grow(cs,d){
   let best=leaf(cs);if(d===0||method==="local")return best;
   let options=[];
   const ps=method==="fixed_hybrid"?[bank[3-d]]:bank;
   for(let p of ps){if(!p)continue;let [a,b]=split(cs,p);if(!a.some(c=>n[c])||!b.some(c=>n[c]))continue;let q=combine(cs,p,leaf(a),leaf(b));options.push(q)}
   options.sort((a,b)=>a.score-b.score);
   for(let q of options.slice(0,3)){let a=grow(q.a.cs,d-1),b=grow(q.b.cs,d-1),z=combine(cs,q.p,a,b);if(z.score<best.score-1e-10)best=z}
   return best;
  }
  // Existing topology can be preserved, or collapsed and regrown from any node.
  function revise(old,d){
   if(!old||!old.p)return grow(old?old.cs:ids,d);
   let keep=combine(old.cs,old.p,revise(old.a,d-1),revise(old.b,d-1));
   if(method==="no_merge")return keep;
   let fresh=grow(old.cs,d);
   return fresh.score<=keep.score?fresh:keep;
  }
  return prior?revise(prior,3):grow(ids,3);
 }
 function predict(t,out){if(t.p){predict(t.a,out);predict(t.b,out)}else{for(let c of t.cs)out[c]=t.s;for(let [c,s] of t.edits)out[c]=s}return out}
 let best=null;
 for(let pen of [.15,.45,1.2,3]){
  let tree=train(pen),p=predict(tree,Array(N).fill(1)),v=ids.reduce((z,c)=>z+va[c].reduce((s,o)=>s+hub(o.y-w*p[c]*o.x),0),0);
  if(!best||v<best.val-1e-10)best={tree,p,val:v,pen};
 }
 return best;
}
let rows=[];
for(let seed=0;seed<12;seed++)for(let task of ["intact","hidden","mixed","scattered"])for(let noise of [0,.18]){
 let r=rng(8701+seed*179),held=shuffle(ids,r).slice(0,16),seen=ids.filter(c=>!held.includes(c));
 let exceptions=task==="mixed"||task==="scattered"?shuffle(seen.filter(c=>!((bit(c,0)^bit(c,1))&&bit(c,2))),r).slice(0,8):[];
 let state=ids.map(c=>task==="intact"?1:exceptions.includes(c)?0:task==="scattered"?1:(bit(c,0)^bit(c,1))&&bit(c,2)?-1:1);
 let num=0,den=0;for(let i=0;i<256;i++){let x=normal(r);num+=x*(1.6*x+.2*normal(r));den+=x*x}let w=num/den;
 let rb=rng(seed+32099),random=logical.map((_,i)=>({name:`random${i}`,v:ids.map(()=>+(rb()<.5))}));
 function sample(st,n){return ids.map(c=>seen.includes(c)?Array.from({length:n},()=>{let x=normal(r),y=1.6*st[c]*x+.25*normal(r);if(r()<noise)y+=4*(r()<.5?-1:1);return {x,y}}):[])}
 let phases=[state,ids.map(()=>1)],data=phases.map(s=>[sample(s,8),sample(s,8)]);
 function summary(t){if(t.p)return `(${t.p.name}?${summary(t.b)}:${summary(t.a)})`;return `${t.s}${t.edits.length?"["+t.edits.map(a=>a.join(":")).join(",")+"]":""}`}
 for(let method of ["context_gate"]){
  let old=null;
  for(let phase=0;phase<2;phase++){
   let st=phases[phase],m=method==="reset"?"hybrid":method,bank=method==="random"?random:method==="fixed_hybrid"?fixed:logical;
   let selected=m;
   if(method==="context_gate"){
    // Two disjoint context folds, using only training observations for fitting
    // and the within-context validation set for inner selection.
    // Refit chosen family on all seen contexts; final held contexts untouched.
    let fold=shuffle(seen,rng(seed+7001+phase)),scores=[];
    for(let family of ["local","adaptive","fixed_hybrid","hybrid"]){
     let risk=0;
     for(let k=0;k<2;k++){
      let hold=new Set(fold.filter((_,i)=>i%2===k));
      let [tr,va]=data[phase],a=tr.map((v,c)=>hold.has(c)?[]:v),b=va.map((v,c)=>hold.has(c)?[]:v);
      let q=fit(a,b,w,family==="fixed_hybrid"?fixed:logical,family,null);
      for(let c of hold)for(let o of va[c])risk+=hub(o.y-w*q.p[c]*o.x);
     }
     scores.push([risk,family]);
    }
    scores.sort((a,b)=>a[0]-b[0]);selected=m=scores[0][1];bank=m==="fixed_hybrid"?fixed:logical;
   }
   let q=fit(...data[phase],w,bank,m,method==="reset"||method==="context_gate"?null:old);old=q.tree;
   const err=cs=>Math.sqrt(avg(cs.map(c=>(w*q.p[c]-1.6*st[c])**2)));
   let changed=ids.filter(c=>st[c]!==1),unchanged=ids.filter(c=>st[c]===1);
   rows.push({seed,task,noise,method,selected,phase,held:err(held),all:err(ids),changed:changed.length?err(changed):null,unchanged:err(unchanged),leaves:q.tree.leaves,splits:q.tree.splits,code:q.tree.code,pen:q.pen,tree:summary(q.tree)});
  }
 }
}
return rows;
}
const rows=experiment(),keys=Object.keys(rows[0]),fmt=r=>keys.map(k=>r[k]===null?"nan":typeof r[k]==="number"?Number(r[k].toFixed(6)):r[k]).join("\t");
console.log(keys.join('\t')+'\n'+rows.map(fmt).join('\n'));
