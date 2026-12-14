// Node.js, no dependencies. Run: node experiments/ick_recursive_attention.js > results/ick_recursive_attention.tsv
function experiment() {
  // Synthetic regression over 6-bit contexts. Test includes entirely unseen contexts.
  // Three grammar levels and three observation influence rules. All share validation.
  const C=64, bit=(c,k)=>(c>>k)&1, ids=Array.from({length:C},(_,i)=>i);
  const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
  const median=a=>{let b=a.slice().sort((x,y)=>x-y),n=b.length;return (b[(n-1)>>1]+b[n>>1])/2};
  function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return (s+.5)/4294967296}}
  const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
  const shuffle=(a,r)=>{a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
  function bank(kind){
    let out=[], seen=new Map();
    function add(name,v,cost){let key=v.join("");if(!seen.has(key)){seen.set(key,out.length);out.push({name,v,cost})}}
    add("global",ids.map(()=>1),1);
    let primary=[];
    for(let i=0;i<6;i++)primary.push({name:`b${i}`,v:ids.map(c=>bit(c,i)),cost:3});
    for(let i=0;i<6;i++)for(let j=i+1;j<6;j++)primary.push({name:`xor${i}${j}`,v:ids.map(c=>bit(c,i)^bit(c,j)),cost:6});
    let clauses=[];
    for(let i=0;i<6;i++)for(let j=i+1;j<6;j++)clauses.push({name:`and${i}${j}`,v:ids.map(c=>bit(c,i)*bit(c,j)),cost:6});
    for(let a of [...primary,...clauses])add(a.name,a.v,a.cost);
    if(kind!=="flat")for(let a of primary)for(let b of clauses){
      add(`${a.name}&${b.name}`,a.v.map((x,i)=>x*b.v[i]),a.cost+b.cost+1);
      if(kind==="veto")add(`${a.name}&!${b.name}`,a.v.map((x,i)=>x*(1-b.v[i])),a.cost+b.cost+2);
    }
    for(let c of ids)add(`local${c}`,ids.map(i=>+(i===c)),8);
    return out;
  }
  const banks=Object.fromEntries(["flat","compose","veto"].map(k=>[k,bank(k)]));
  // Weighted forward orthogonal pursuit on context-level sufficient statistics.
  // A signed observation weight is allowed only if all aggregated context
  // weights remain nonnegative; otherwise reject that signed fit, use zero.
  function fit(obs,val,held,truth,rare,kind,influence){
    let sums=ids.map(()=>0), count=ids.map(()=>0), flags=0, hits=0, allbad=0, reject=0;
    let per=ids.map(c=>obs.filter(o=>o.c===c));
    // Predict each training observation using the other half of its context.
    let errors=obs.map(o=>o.y-median(per[o.c].filter(p=>p.fold!==o.fold).map(p=>p.y)));
    let center=median(errors), sigma=Math.max(.15,1.4826*median(errors.map(e=>Math.abs(e-center))));
    let weights=obs.map((o,i)=>{let flag=Math.abs(errors[i]-center)>3.5*sigma;flags+=+flag;hits+=+(flag&&o.bad);allbad+=+o.bad;return !flag||influence==="ordinary"?1:influence==="ignore"?0:-.25});
    for(let i=0;i<obs.length;i++){let {c,y}=obs[i];count[c]+=weights[i];sums[c]+=weights[i]*y}
    if(count.some(v=>v<0)||count.some((v,i)=>v===0&&Math.abs(sums[i])>1e-10)){
      reject=1;count.fill(0);sums.fill(0);for(let i=0;i<obs.length;i++){let w=Math.max(0,weights[i]),{c,y}=obs[i];count[c]+=w;sums[c]+=w*y}
    }
    const root=count.map(Math.sqrt), target=ids.map(c=>count[c]>0?sums[c]/root[c]:0);
    const dot=(a,b)=>{let s=0;for(let i=0;i<C;i++)s+=a[i]*b[i];return s};
    const dictionary=banks[kind], original=dictionary.map(a=>a.v.map((v,c)=>v*root[c]));
    const huber=e=>Math.abs(e)<=.6?.5*e*e:.6*(Math.abs(e)-.3);
    let best=null;
    for(let lambda of [.025,.10,.4]){
      let R=original.map(a=>a.slice()),res=target.slice(),pred=ids.map(()=>0),basis=[],extension=[],used=new Set(),cost=0,hasVeto=0;
      for(let step=0;step<=12;step++){
        const vl=mean(val.map(o=>huber(pred[o.c]-o.y)));
        if(best===null||vl<best.val){let rmse=cs=>Math.sqrt(mean(cs.map(c=>(pred[c]-truth[c])**2)));best={val:vl,rmse:rmse(ids),held:rmse(held),rare:rare.length?rmse(rare):null,atoms:step,cost,veto:hasVeto,flags,hits,allbad,reject}}
        if(step===12)break;
        let j=-1,score=0,alpha=0,norm=0;
        for(let k=0;k<R.length;k++)if(!used.has(k)){let d=dot(R[k],R[k]);if(d<1e-8)continue;let a=dot(R[k],res),s=a*a/d-lambda*dictionary[k].cost;if(s>score){j=k;score=s;alpha=a;norm=Math.sqrt(d)}}
        if(j<0)break;
        let q=R[j].map(v=>v/norm), ext=dictionary[j].v.slice();
        for(let k=0;k<basis.length;k++){let a=dot(original[j],basis[k]);for(let c=0;c<C;c++)ext[c]-=a*extension[k][c]}
        ext=ext.map(v=>v/norm);let coef=alpha/norm;
        for(let c=0;c<C;c++){pred[c]+=coef*ext[c];res[c]-=coef*q[c]}
        for(let k=0;k<R.length;k++){let a=dot(R[k],q);for(let c=0;c<C;c++)R[k][c]-=a*q[c]}
        basis.push(q);extension.push(ext);used.add(j);cost+=dictionary[j].cost;hasVeto+=+dictionary[j].name.includes("&!");
      }
    }
    return best;
  }
  let rows=[];
  for(let seed=0;seed<12;seed++)for(let task of ["flat","recursive","exceptions"])for(let noise of ["clean","symmetric","biased"]){
    let r=rng(731+seed*939), held=shuffle(ids,r).slice(0,16),train=ids.filter(c=>!held.includes(c)),rare=task==="exceptions"?shuffle(train,r).slice(0,4):[];
    let truth=ids.map(c=>.4+1.6*(bit(c,0)^bit(c,1))*(task==="flat"?1:1-bit(c,2)*bit(c,3))-.7*bit(c,4)+(rare.includes(c)?2.4:0));
    function generate(n){let out=[];for(let c of train)for(let i=0;i<n;i++){let bad=noise!=="clean"&&r()<.18;let y=truth[c]+.3*normal(r)+(bad?4.5*(noise==="biased"?1:r()<.5?-1:1):0);out.push({c,y,bad,fold:i%2})}return out}
    let obs=generate(12),val=generate(8);
    for(let [kind,influence] of [["flat","ordinary"],["compose","ordinary"],["veto","ordinary"],["veto","ignore"],["veto","reverse"],["compose","ignore"]]){
      let z=fit(obs,val,held,truth,rare,kind,influence);rows.push({seed,task,noise,kind,influence,...z});
    }
  }
  return rows;
}
const rows=experiment();
const key=["seed","task","noise","kind","influence","val","rmse","held","rare","atoms","cost","veto","flags","hits","allbad","reject"];
console.log(key.join('\t')+'\n'+rows.map(r=>key.map(k=>r[k]===null?'nan':typeof r[k]==='number'?Number(r[k].toFixed(6)):r[k]).join('\t')).join('\n'));
