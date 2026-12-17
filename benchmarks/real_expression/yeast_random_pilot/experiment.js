function experiment(raw,seed){
 const pref="TGCATTTTTTTCAC",suff="GGTTACGGCTGTT",alphabet="ACGT",K=6,V=4**K,seen=new Set(),seq=[],y=[];
 for(let line of raw.trim().split(/\r?\n/)){let [s,v]=line.split("\t");if(!/^[ACGT]+$/.test(s)||!s.startsWith(pref)||!s.endsWith(suff)||!Number.isFinite(+v))continue;let a=s.slice(pref.length,-suff.length);if(seen.has(a))continue;seen.add(a);seq.push(a);y.push(+v)}
 const n=seq.length;let state=seed>>>0;function rng(){state=(Math.imul(state,1664525)+1013904223)>>>0;return(state+.5)/4294967296}
 let ids=Array.from({length:n},(_,i)=>i);for(let i=n-1;i>0;i--){let j=Math.floor(rng()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]]}
 let D=ids.slice(0,1800),C=ids.slice(1800,2300),Val=ids.slice(2300,2700),T=ids.slice(2700),DC=D.concat(C),mask=new Uint8Array(n);D.forEach(i=>mask[i]=1);
 const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s};
 const avg=(a,idx)=>idx.reduce((s,i)=>s+a[i],0)/idx.length;
 function canon(k){let v=k,z=0;for(let i=0;i<K;i++){z=4*z+3-v%4;v=Math.floor(v/4)}return Math.min(k,z)}
 function word(k){let s="";for(let i=0;i<K;i++){s=alphabet[k%4]+s;k=Math.floor(k/4)}return s}
 const powers=Array.from({length:K},(_,i)=>4**(K-1-i));
 const neigh=k=>[...new Set(powers.flatMap(w=>[0,1,2,3].filter(b=>b!==Math.floor(k/w)%4).map(b=>canon(k+(b-Math.floor(k/w)%4)*w))))];
 const words=Array.from({length:V},(_,k)=>({key:String(k),members:[k],rows:[],v:null}));
 const short=Array.from({length:65},(_,i)=>({key:"s"+i,rows:[],v:[]}));
 for(let i=0;i<n;i++){let s=seq[i],a=Array.from(s,v=>alphabet.indexOf(v)),counts=new Uint16Array(64),kk=new Set();
  for(let j=0;j+2<a.length;j++)counts[16*a[j]+4*a[j+1]+a[j+2]]++;
  for(let j=0;j+K<=a.length;j++){let k=0;for(let h=0;h<K;h++)k=k*4+a[j+h];kk.add(canon(k))}
  for(let k of kk)words[k].rows.push(i);
  short[0].rows.push(i);short[0].v.push(s.length-80);
  for(let k=0;k<64;k++)if(counts[k]){short[k+1].rows.push(i);short[k+1].v.push(counts[k])}
 }
 for(let w of words)w.count=w.rows.reduce((s,i)=>s+mask[i],0);
 let eligible=words.filter(w=>w.count>=5),groupCache=new Map();
 function group(members){members=[...new Set(members)].sort((a,b)=>a-b);if(members.length===1)return words[members[0]];let key=members.join(",");if(!groupCache.has(key)){let rows=[...new Set(members.flatMap(k=>words[k].rows))].sort((a,b)=>a-b);groupCache.set(key,{key,members,rows,v:null,count:rows.reduce((s,i)=>s+mask[i],0)})}return groupCache.get(key)}
 function fit(cols,idx,alpha){
  let train=new Uint8Array(n);idx.forEach(i=>train[i]=1);let ym=avg(y,idx),yc=y.map(v=>v-ym);
  let X=cols.map(c=>{let rows=[],vals=c.v?[]:null,sum=0;for(let j=0;j<c.rows.length;j++){let i=c.rows[j];if(train[i]){rows.push(i);let v=c.v?c.v[j]:1;sum+=v;if(vals)vals.push(v)}}return {rows,vals,mean:sum/idx.length}});
  let p=cols.length,b=new Float64Array(p),mu=X.map(x=>x.mean);
  for(let j=0;j<p;j++){let x=X[j];for(let k=0;k<x.rows.length;k++)b[j]+=(x.vals?x.vals[k]:1)*yc[x.rows[k]]}
  function op(w){let out=new Float64Array(p),pred=new Float64Array(n),m=dot(w,mu);
   for(let j=0;j<p;j++){let x=X[j],z=w[j];for(let k=0;k<x.rows.length;k++)pred[x.rows[k]]+=z*(x.vals?x.vals[k]:1)}
   for(let j=0;j<p;j++){let x=X[j],z=alpha*w[j];for(let k=0;k<x.rows.length;k++)z+=(x.vals?x.vals[k]:1)*(pred[x.rows[k]]-m);out[j]=z}return out
  }
  let w=new Float64Array(p),r=Float64Array.from(b),q=Float64Array.from(b),ss=dot(r,r),initial=ss,it=0;
  for(;it<500&&ss>1e-14*Math.max(1,initial);it++){let z=op(q),a=ss/dot(q,z);for(let j=0;j<p;j++){w[j]+=a*q[j];r[j]-=a*z[j]}let next=dot(r,r),c=next/ss;for(let j=0;j<p;j++)q[j]=r[j]+c*q[j];ss=next}
  if(ss>1e-8*Math.max(1,initial))throw Error("CG did not converge: "+ss/initial);
  let pred=new Float64Array(n).fill(ym-dot(w,mu));for(let j=0;j<p;j++){let c=cols[j];for(let k=0;k<c.rows.length;k++)pred[c.rows[k]]+=w[j]*(c.v?c.v[k]:1)}
  return {pred,it}
 }
 function mse(pred,idx){return idx.reduce((s,i)=>s+(y[i]-pred[i])**2,0)/idx.length}
 function residual(cols){let pred=fit(short.concat(cols),D,5).pred,r=y.map((v,i)=>v-pred[i]),m=avg(r,D);return r.map(v=>v-m)}
 function score(w,r){let s=0;for(let i of w.rows)if(mask[i])s+=r[i];return s/Math.sqrt(Math.max(1,w.count*(1-w.count/D.length)))}
 function grow(pool){let bank=[],covered=new Set();for(let round=0;round<4;round++){
  let res=residual(bank),scores=new Map(eligible.map(w=>[w.members[0],score(w,res)]));
  let top=eligible.filter(w=>!covered.has(w.members[0])).sort((a,b)=>Math.abs(scores.get(b.members[0]))-Math.abs(scores.get(a.members[0]))).slice(0,64);
  let cand=new Map();for(let w of top){cand.set(w.key,w);if(!pool)continue;let k=w.members[0],sg=Math.sign(scores.get(k)),a=neigh(k).filter(v=>scores.has(v)&&sg*scores.get(v)>.5).sort((a,b)=>sg*(scores.get(b)-scores.get(a))).slice(0,3);for(let v of a){let g=group([k,v]);cand.set(g.key,g)}for(let j=2;j<=a.length;j++){let g=group([k,...a.slice(0,j)]);cand.set(g.key,g)}}
  let ranked=[...cand.values()].map(w=>({w,z:Math.abs(score(w,res))-.3*Math.sqrt(w.members.length-1)})).sort((a,b)=>b.z-a.z),used=new Set();let count=0;
  for(let {w} of ranked){if(w.members.some(k=>used.has(k)))continue;bank.push(w);w.members.forEach(k=>{used.add(k);covered.add(k)});if(++count===16)break}
 }return bank}
 let exact=grow(false),pooled=grow(true),edits=[],trace=[];
 let pc=new Set(pooled.flatMap(w=>w.members.flatMap(k=>[k,...neigh(k)]))),basekeys=new Set(pooled.map(w=>w.key)),options=eligible.filter(w=>pc.has(w.members[0])&&!basekeys.has(w.key));
 for(let i=0;i<8;i++){let cols=pooled.concat(edits),r=residual(cols),base=mse(fit(short.concat(cols),D,5).pred,C),cand=options.filter(w=>!edits.includes(w)).map(w=>({w,z:Math.abs(score(w,r))})).sort((a,b)=>b.z-a.z).slice(0,12),best=null;
  for(let {w} of cand){let err=mse(fit(short.concat(cols,[w]),D,5).pred,C);if(!best||err<best.err)best={w,err}}
  if(!best||base-best.err<=.001)break;edits.push(best.w);trace.push({word:word(best.w.members[0]),gain:base-best.err})
 }
 let out={};for(let [name,cols] of Object.entries({short:[],exact64:exact,pooled64:pooled,pooled_revision:pooled.concat(edits),all6:eligible})){
  let best=null;for(let alpha of [1,5,20,80]){let f=fit(short.concat(cols),DC,alpha),err=mse(f.pred,Val);if(!best||err<best.val)best={...f,alpha,val:err}}
  let ym=avg(y,T),pm=avg(best.pred,T),sst=T.reduce((s,i)=>s+(y[i]-ym)**2,0),sp=T.reduce((s,i)=>s+(best.pred[i]-pm)**2,0),cov=T.reduce((s,i)=>s+(y[i]-ym)*(best.pred[i]-pm),0),test=mse(best.pred,T);
  out[name]={testMSE:test,r2:1-test*T.length/sst,pearson:cov/Math.sqrt(sst*sp),valMSE:best.val,alpha:best.alpha,channels:cols.length,totalColumns:cols.length+short.length,iterations:best.it,bank:name==="all6"?null:cols.map(w=>w.members.map(word)),testPred:T.map(i=>best.pred[i])};
 }
 return {seed,n,split:{D:D.length,C:C.length,V:Val.length,T:T.length},eligible:eligible.length,testIndices:T,testY:T.map(i=>y[i]),testMeanMSE:T.reduce((s,i)=>s+(y[i]-avg(y,DC))**2,0)/T.length,trace,out}
}
const fs=require('fs'); const raw=fs.readFileSync(process.argv[2],'utf8'); console.log(JSON.stringify(experiment(raw,Number(process.argv[3]||27101)),null,2));
