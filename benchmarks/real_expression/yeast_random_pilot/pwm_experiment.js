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
 const seqWords=Array.from({length:n},()=>[]);
 for(let w of words)for(let i of w.rows)seqWords[i].push(w.members[0]);
 const digits=Array.from({length:V},(_,k)=>powers.map(p=>Math.floor(k/p)%4));
 const rc=digits.map(a=>a.reduceRight((v,b)=>4*v+3-b,0));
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
  return {pred,it,w,objective:idx.reduce((a,i)=>a+(y[i]-pred[i])**2,0)+alpha*dot(w,w)}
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
 let exact=grow(false);
 const initial=Math.log(.15),rowsAll=Array.from({length:n},(_,i)=>i);
 let seeds=exact.map(w=>w.members[0]);
 function initialMatrix(k){return digits[k].flatMap(b=>Array.from({length:4},(_,a)=>a===b?0:initial))}
 function column(logs,k){
  let scores=new Float64Array(V),win=new Uint16Array(V);
  for(let w=0;w<V;w++){let a=digits[w],v=0;for(let j=0;j<K;j++)v+=logs[4*j+a[j]];scores[w]=v}
  for(let w=0;w<V;w++){let v=rc[w];win[w]=scores[v]>scores[w]?v:w}
  let vals=new Float64Array(n),winner=new Uint16Array(n);
  for(let i=0;i<n;i++){let best=-Infinity,ww=0;for(let w of seqWords[i]){let v=win[w];if(scores[v]>best){best=scores[v];ww=v}}vals[i]=Math.exp(best);winner[i]=ww}
  return {key:"p"+k,members:[k],rows:rowsAll,v:vals,winner,logs}
 }
 const makeBank=logs=>logs.map((v,i)=>column(v,seeds[i]));
 const ref=seeds.map(initialMatrix);
 const penalty=logs=>2*logs.reduce((s,a,i)=>s+a.reduce((v,b,j)=>v+(b-ref[i][j])**2,0),0);
 const fixed=makeBank(ref);
 let logs=ref.map(v=>v.slice()),learned=fixed,model=fit(short.concat(learned),D,5),obj=model.objective+penalty(logs),trace=[{step:0,objective:obj}];
 for(let it=0;it<4;it++){
  let delta=logs.map((a,k)=>{
   let g=new Float64Array(4*K),h=new Float64Array(4*K),coef=model.w[short.length+k],col=learned[k];
   for(let i of D){let z=coef*col.v[i],err=y[i]-model.pred[i],b=digits[col.winner[i]];for(let j=0;j<K;j++){let a=4*j+b[j];g[a]+=err*z;h[a]+=z*z}}
   return a.map((v,j)=>ref[k][j]===0?0:Math.max(-.75,Math.min(.75,(g[j]-2*(v-ref[k][j]))/(h[j]+2))))
  });
  let accepted=false;
  for(let scale of [1,.5]){
   let next=logs.map((v,k)=>v.map((a,j)=>Math.max(Math.log(.01),Math.min(0,a+scale*delta[k][j]))));
   let nb=makeBank(next),nf=fit(short.concat(nb),D,5),o=nf.objective+penalty(next);
   if(o<obj-1e-6){logs=next;learned=nb;model=nf;obj=o;trace.push({step:it+1,objective:o,scale});accepted=true;break}
  }
  if(!accepted)break
 }
 let exactFit=fit(short.concat(exact),D,5),rank=learned.map((w,k)=>{
  let v=new Uint8Array(n);for(let i of exact[k].rows)v[i]=1;
  let coef=exactFit.w[short.length+k],gain=0;for(let i of D){let change=coef*(w.v[i]-v[i]),e=y[i]-exactFit.pred[i];gain+=2*e*change-change**2}
  return {k,gain}
 }).sort((a,b)=>b.gain-a.gain);
 let choice=null,choiceScores=[];
 for(let count of [0,8,16,32,64]){
  let use=new Set(rank.slice(0,count).map(v=>v.k)),bank=exact.map((w,k)=>use.has(k)?learned[k]:w),err=mse(fit(short.concat(bank),D,5).pred,C);
  choiceScores.push({count,mse:err});if(!choice||err<choice.err)choice={count,err,bank}
 }
 let out={};for(let [name,cols] of Object.entries({short:[],exact64:exact,fixed_pwm:fixed,learned_pwm:learned,partial_pwm:choice.bank,all6:eligible})){
  let best=null;for(let alpha of (name==='all6'?[1,5,20,80,320,1280,5120]:[1,5,20,80,320])){let f=fit(short.concat(cols),DC,alpha),err=mse(f.pred,Val);if(!best||err<best.val)best={...f,alpha,val:err}}
  let ym=avg(y,T),pm=avg(best.pred,T),sst=T.reduce((s,i)=>s+(y[i]-ym)**2,0),sp=T.reduce((s,i)=>s+(best.pred[i]-pm)**2,0),cov=T.reduce((s,i)=>s+(y[i]-ym)*(best.pred[i]-pm),0),test=mse(best.pred,T);
  out[name]={testMSE:test,r2:1-test*T.length/sst,pearson:cov/Math.sqrt(sst*sp),valMSE:best.val,alpha:best.alpha,channels:cols.length,totalColumns:cols.length+short.length,iterations:best.it,bank:name==="all6"?null:cols.map(w=>w.members.map(word)),testPred:T.map(i=>best.pred[i])};
 }
 return {seed,n,split:{D:D.length,C:C.length,V:Val.length,T:T.length},eligible:eligible.length,testIndices:T,testY:T.map(i=>y[i]),pwmMatrices:logs,choiceScores,choice:choice.count,rank,seedWords:seeds.map(word),testMeanMSE:T.reduce((s,i)=>s+(y[i]-avg(y,DC))**2,0)/T.length,trace,out}
}
const fs=require('fs'); const raw=fs.readFileSync(process.argv[2],'utf8'); console.log(JSON.stringify(experiment(raw,Number(process.argv[3]||27201)),null,2));
