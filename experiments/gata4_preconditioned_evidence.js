// Node.js, no dependencies. Arguments: PBM TSV, seeds. Frozen CNN tangent-space residual discovery.
function experiment(raw,seeds=6){
const C=8,K=6,D=4*K,R=3,NT=12;
function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s};
const rc=s=>s.split("").reverse().map(c=>"TGCA"["ACGT".indexOf(c)]).join("");
const key=s=>s<rc(s)?s:rc(s);
const parse=s=>{let m=new Map();for(let l of s.trim().split("\n").slice(1)){let [seq,v]=l.split("\t"),y=+v;if(!/^[ACGT]{10}$/.test(seq)||!Number.isFinite(y))continue;let k=key(seq);if(!m.has(k))m.set(k,[]);m.get(k).push(y)}return [...m].map(([seq,a])=>({seq,x:Uint8Array.from(seq,c=>"ACGT".indexOf(c)),y:a.reduce((s,v)=>s+v,0)/a.length}))};
const a=parse(raw[0]);
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function correlation(a,b){let n=a.length,am=a.reduce((s,v)=>s+v,0)/n,bm=b.reduce((s,v)=>s+v,0)/n,x=0,y=0,z=0;for(let i=0;i<n;i++){let p=a[i]-am,q=b[i]-bm;x+=p*q;y+=p*p;z+=q*q}return x/Math.sqrt(y*z)}
function ranks(a){let ix=a.map((_,i)=>i).sort((i,j)=>a[i]-a[j]),r=Array(a.length);for(let i=0;i<ix.length;){let j=i+1;while(j<ix.length&&a[ix[j]]===a[ix[i]])j++;for(let k=i;k<j;k++)r[ix[k]]=(i+j-1)/2;i=j}return r}
function model(rank,r){let n=rank?C*rank+rank*D:C*D;let p=new Float64Array(n+C+C+1);for(let i=0;i<n;i++)p[i]=normal(r)*(rank?.18:.12);for(let i=n+C;i<n+2*C;i++)p[i]=normal(r)*.12;return {rank,n,p}}
function weights(m){if(!m.rank)return m.p.subarray(0,C*D);let w=new Float64Array(C*D),r=m.rank;for(let c=0;c<C;c++)for(let j=0;j<D;j++){for(let k=0;k<r;k++)w[c*D+j]+=m.p[c*r+k]*m.p[C*r+k*D+j];if(m.residual)w[c*D+j]+=m.p[C*r+r*D+c*D+j]}if(m.mask)for(let k=0;k<m.mask.length;k++)w[m.mask[k]]+=m.p[C*r+r*D+k];return w}
function forward(m,w,x,grad,dy){let p=m.p,n=m.n,out=p[n+2*C],h=new Float64Array(C),pos=new Int8Array(C),rev=new Int8Array(C);
for(let c=0;c<C;c++){let best=0,bi=-1,br=0;for(let s=0;s<=10-K;s++)for(let f=0;f<2;f++){let v=p[n+c];for(let j=0;j<K;j++)v+=w[c*D+j*4+(f?3-x[9-s-j]:x[s+j])];if(v>best){best=v;bi=s;br=f}}h[c]=best;pos[c]=bi;rev[c]=br;out+=best*p[n+C+c]}
if(grad){let e=out-dy;grad.p[n+2*C]+=e;for(let c=0;c<C;c++){grad.p[n+C+c]+=e*h[c];if(pos[c]<0)continue;let d=e*p[n+C+c];grad.p[n+c]+=d;for(let j=0;j<K;j++)grad.w[c*D+j*4+(rev[c]?3-x[9-pos[c]-j]:x[pos[c]+j])]+=d}}
return out}
function train(m,data,epochs,seed,anneal=false){let rng2=rng(seed),p=m.p,ma=new Float64Array(p.length),va=new Float64Array(p.length),t=0;for(let e=0;e<epochs;e++){let list=shuffle(data,rng2);for(let off=0;off<list.length;off+=32){let g={p:new Float64Array(p.length),w:new Float64Array(C*D)},w=weights(m),end=Math.min(off+32,list.length);for(let i=off;i<end;i++)forward(m,w,list[i].x,g,list[i].target);
if(m.rank){let r=m.rank;for(let c=0;c<C;c++)for(let k=0;k<r;k++)for(let j=0;j<D;j++){let v=g.w[c*D+j];g.p[c*r+k]+=v*p[C*r+k*D+j];g.p[C*r+k*D+j]+=v*p[c*r+k]}if(m.residual)g.p.set(g.w,C*r+r*D);if(m.mask)for(let k=0;k<m.mask.length;k++)g.p[C*r+r*D+k]=g.w[m.mask[k]];}else g.p.set(g.w);
t++;for(let i=0;i<p.length;i++){let v=g.p[i]/(end-off)+.001*p[i];ma[i]=.9*ma[i]+.1*v;va[i]=.999*va[i]+.001*v*v;p[i]-=.008*(ma[i]/(1-.9**t))/(Math.sqrt(va[i]/(1-.999**t))+1e-8)}
if(m.residual&&anneal){let a=C*m.rank+m.rank*D,scale=Math.max(0,1-(e+1)/epochs)/Math.max(1e-12,1-e/epochs);if(end===list.length){for(let i=a;i<m.n;i++)p[i]*=scale;}}
}}return m}
function clone(m){return {...m,p:m.p.slice()}}
function norm(v){let d=Math.sqrt(dot(v,v))||1;return v.map(x=>x/d)}
function canonical(m){
let q=clone(m);if(q.rank)throw Error("canonical expects dense");
for(let c=0;c<C;c++)for(let j=0;j<K;j++){let off=c*D+j*4,avg=0;for(let b=0;b<4;b++)avg+=q.p[off+b]/4;for(let b=0;b<4;b++)q.p[off+b]-=avg;q.p[q.n+c]+=avg;}return q;
}
function rewrite(m,r,random,rank=R){let w=weights(m),vs=[];for(let k=0;k<rank;k++){let v=Float64Array.from({length:D},()=>normal(r));for(let it=0;it<(random?1:40);it++){if(!random){let a=Float64Array.from({length:C},(_,c)=>dot(w.subarray(c*D,c*D+D),v));v=Float64Array.from({length:D},(_,j)=>a.reduce((s,x,c)=>s+x*w[c*D+j],0))}for(let u of vs){let d=dot(v,u);for(let j=0;j<D;j++)v[j]-=d*u[j]}v=norm(v)}vs.push(v)}
let q=model(rank,r);for(let k=0;k<rank;k++){q.p.set(vs[k],C*rank+k*D);for(let c=0;c<C;c++)q.p[c*rank+k]=dot(w.subarray(c*D,c*D+D),vs[k])}q.p.set(m.p.subarray(m.n),q.n);return q}

const L=C*D;
const vec=(n,f)=>Float64Array.from({length:n},(_,i)=>f(i));
const add=(a,b)=>a.map((v,i)=>v+b[i]),mul=(a,c)=>a.map(v=>v*c);
const outer=(a,b)=>vec(a.length*b.length,i=>a[Math.floor(i/b.length)]*b[i%b.length]);
function orth(v,bank){let q=v.slice();for(const u of bank){let c=dot(q,u);for(let i=0;i<q.length;i++)q[i]-=c*u[i];}return norm(q)}
function projector(m){
 let u=[],v=[];for(let k=0;k<m.rank;k++){u.push(orth(vec(C,i=>m.p[i*m.rank+k]),u));v.push(orth(m.p.slice(C*m.rank+k*D,C*m.rank+(k+1)*D),v));}
 return function(x){let z=x.slice();for(let j=0;j<D;j++)for(const a of u){let s=0;for(let c=0;c<C;c++)s+=a[c]*z[c*D+j];for(let c=0;c<C;c++)z[c*D+j]-=s*a[c];}for(let c=0;c<C;c++)for(const b of v){let s=dot(z.subarray(c*D,(c+1)*D),b);for(let j=0;j<D;j++)z[c*D+j]-=s*b[j];}return z};
}
function tangent(m,data){
 let w=weights(m),project=projector(m);
 return data.map(d=>{let base=forward(m,w,d.x),g={p:new Float64Array(m.p.length),w:new Float64Array(L)};forward(m,w,d.x,g,base-1);return {...d,base,f:project(g.w)}});
}
function cov(data){let a=Array.from({length:L},()=>new Float64Array(L));for(const d of data)for(let i=0;i<L;i++)for(let j=0;j<=i;j++)a[i][j]+=d.f[i]*d.f[j]/data.length;for(let i=0;i<L;i++)for(let j=0;j<i;j++)a[j][i]=a[i][j];return a}
function gradient(data){let g=new Float64Array(L);for(const d of data)for(let i=0;i<L;i++)g[i]+=d.f[i]*d.res/data.length;return g}
function matvec(A,x){return Float64Array.from(A,a=>dot(a,x))}
function eig(A,k,r){let bank=[],shift=Math.max(...A.map(a=>a.reduce((s,v)=>s+Math.abs(v),0)))+1e-12;for(let j=0;j<k;j++){let v=orth(vec(A.length,()=>normal(r)),bank);for(let it=0;it<55;it++)v=orth(add(matvec(A,v),mul(v,shift)),bank);bank.push(v)}return bank}
function spaces(G,k,mode,r){
 let sum=G.reduce(add),left=Array.from({length:C},()=>new Float64Array(C)),right=Array.from({length:D},()=>new Float64Array(D));
 for(let i=0;i<C;i++)for(let j=0;j<C;j++){let s=dot(sum.subarray(i*D,(i+1)*D),sum.subarray(j*D,(j+1)*D));if(mode==="cross")for(const g of G)s-=dot(g.subarray(i*D,(i+1)*D),g.subarray(j*D,(j+1)*D));left[i][j]=s;}
 for(let i=0;i<D;i++)for(let j=0;j<D;j++){let s=0;for(let c=0;c<C;c++){s+=sum[c*D+i]*sum[c*D+j];if(mode==="cross")for(const g of G)s-=g[c*D+i]*g[c*D+j];}right[i][j]=s;}
 let us=[],vs=[];
 if(mode==="random"){for(let j=0;j<k;j++){us.push(orth(vec(C,()=>normal(r)),us));vs.push(orth(vec(D,()=>normal(r)),vs));}}
 else {us=eig(left,k,r);vs=eig(right,k,r)}
 return {us,vs};
}
function cg(A,b,lambda=.03,max=60){let x=new Float64Array(b.length),r=b.slice(),p=r.slice(),rr=dot(r,r);for(let it=0;it<max&&rr>1e-18;it++){let q=add(matvec(A,p),mul(p,lambda)),den=dot(p,q);if(den<=0)break;let alpha=rr/den;x=add(x,mul(p,alpha));r=add(r,mul(q,-alpha));let next=dot(r,r);p=add(r,mul(p,next/rr));rr=next;}return x}
function fit(B,A,g,lambda){let AB=B.map(b=>matvec(A,b)),M=B.map(b=>vec(B.length,j=>dot(b,AB[j]))),rhs=vec(B.length,i=>dot(B[i],g)),co=cg(M,rhs,lambda);return B.reduce((s,b,i)=>add(s,mul(b,co[i])),new Float64Array(L))}
function loss(w,data,clean=false){return data.reduce((s,d)=>s+(dot(w,d.f)-(clean?d.truth:d.res))**2,0)/data.length}
function gain(w,d){let p=dot(w,d.f);return 2*p*d.res-p*p}
function summarizeGain(w,batches){let v=batches.map(b=>b.reduce((s,d)=>s+gain(w,d),0)/b.length),m=v.reduce((s,x)=>s+x,0)/v.length;let se=Math.sqrt(v.reduce((s,x)=>s+(x-m)**2,0)/(v.length*(v.length-1)));return {m,se}}
function makeAtom(r,project,data,sparse=false){let w=project(sparse?vec(L,i=>i===Math.floor(0)?1:0):outer(norm(vec(C,()=>normal(r))),norm(vec(D,()=>normal(r)))));if(sparse){let q=new Float64Array(L);q[Math.floor(r()*L)]=1;w=project(q);}let rms=Math.sqrt(data.reduce((s,d)=>s+dot(w,d.f)**2,0)/data.length);return rms>1e-8?mul(w,1/rms):w}
function choose(bank,validation,lambda){return bank.reduce((a,b)=>loss(a.w,validation)+lambda*a.cost<=loss(b.w,validation)+lambda*b.cost?a:b)}
let rows=[];
for(let seed=0;seed<seeds;seed++){
 let r=rng(173+(seed+28)*100),split=shuffle(a,r),initial=split.slice(0,500),discovery=split.slice(500,1100),validation=split.slice(1100,1340),confirmation=split.slice(1340,1700),test=split.slice(1700,2900);
 let mean=initial.reduce((s,d)=>s+d.y,0)/initial.length,sd=Math.sqrt(initial.reduce((s,d)=>s+(d.y-mean)**2,0)/initial.length);
 for(let d of [...initial,...discovery,...validation,...confirmation,...test])d.target=(d.y-mean)/sd;
 let mid=train(model(0,r),initial,12,seed+1000),base=train(rewrite(mid,rng(seed+510),false,3),initial,4,seed+2000),project=projector(base);
 let D0=tangent(base,discovery),V0=tangent(base,validation),Q0=tangent(base,confirmation),T0=tangent(base,test);
 let rms=Math.sqrt(D0.reduce((s,d)=>s+dot(d.f,d.f),0)/D0.length);for(let d of [...D0,...V0,...Q0,...T0])d.f=mul(d.f,1/rms);
 let A=cov(D0);
 for(let task of ["null","planted_rank1","planted_sparse","real_clean","real_noisy"]){
  let rr=rng(seed+9123),truthAtom=makeAtom(rr,project,D0,task==="planted_sparse"),planted=task.startsWith("planted"),real=task.startsWith("real");
  function batch(data,noisy){let nuisance=makeAtom(rr,project,D0);return data.map(d=>{let truth=real?d.target-d.base:planted?.65*dot(truthAtom,d.f):0;let noise=noisy?1.3*dot(nuisance,d.f)+.7*normal(rr):0;return {...d,truth,res:truth+noise}})}
  let noisy=task!=="real_clean",D=Array.from({length:4},(_,i)=>batch(D0.slice(i*150,(i+1)*150),noisy)),V=Array.from({length:4},(_,i)=>batch(V0.slice(i*60,(i+1)*60),noisy)),Q=Array.from({length:6},(_,i)=>batch(Q0.slice(i*60,(i+1)*60),noisy)),T=batch(T0,false),flat=D.flat(),vf=V.flat(),G=D.map(gradient),g=gradient(flat);
  let zero={name:"zero",w:new Float64Array(L),cost:0},banks={pooled:[zero],cross:[zero],pre_pooled:[zero],pre_cross:[zero],random:[zero],sparse:[zero]},pre=G.map(g=>cg(A,g,.03,45));
  for(let mode of ["pooled","cross","random","pre_pooled","pre_cross"]){let {us,vs}=spaces(mode.startsWith("pre_")?pre:G,3,mode.replace("pre_",""),rng(seed+778));for(let k of [1,2,3]){let B=[];for(let i=0;i<k;i++)for(let j=0;j<k;j++)B.push(project(outer(us[i],vs[j])));for(let lam of [.01,.1])banks[mode].push({name:mode+k+":"+lam,w:fit(B,A,g,lam),cost:k*(C+L/C)+k*k});}}
  let ix=Array.from(g.keys()).sort((i,j)=>Math.abs(g[j])-Math.abs(g[i]));for(let k of [1,4,12]){let B=ix.slice(0,k).map(j=>project(vec(L,i=>+(i===j))));for(let lam of [.01,.1])banks.sparse.push({name:"sparse"+k+":"+lam,w:fit(B,A,g,lam),cost:1.5*k});}
  let dense=[zero,...[.001,.01,.1,1].map(lam=>({name:"ridge:"+lam,w:cg(A,g,lam),cost:L}))];
  const all=[...banks.pooled,...banks.cross,...banks.pre_pooled,...banks.pre_cross,...banks.sparse];
  let selected={zero,pooled:choose(banks.pooled,vf,0),cross:choose(banks.cross,vf,0),pre_pooled:choose(banks.pre_pooled,vf,0),pre_cross:choose(banks.pre_cross,vf,0),random:choose(banks.random,vf,0),sparse:choose(banks.sparse,vf,0),ridge:choose(dense,vf,0),adaptive:choose(all,vf,.001)};
  for(let mode of ["pooled","cross","pre_pooled","pre_cross","adaptive"]){let m=selected[mode],{m:gain,se}=summarizeGain(m.w,Q);selected[mode+"_confirmed"]=gain>1.5*se?m:zero;}
  function nonlinear(m){let w=add(weights(base),mul(project(m.w),1/rms));return d=>forward(base,w,d.x);}
  // A separate deployment gate: use actual nonlinear predictions on the same
  // validation and confirmation splits, never choose using final test data.
  if(real){const candidates=[zero,...all,...dense],vscore=m=>{let f=nonlinear(m);return vf.reduce((s,d)=>s+(f(d)-d.base-d.res)**2,0)/vf.length+.001*m.cost;};let best=candidates.reduce((a,b)=>vscore(a)<=vscore(b)?a:b);let f=nonlinear(best),gains=Q.map(b=>b.reduce((s,d)=>s+d.res*d.res-(f(d)-d.base-d.res)**2,0)/b.length),avg=gains.reduce((s,v)=>s+v,0)/gains.length,se=Math.sqrt(gains.reduce((s,x)=>s+(x-avg)**2,0)/(gains.length*(gains.length-1)));selected.nonlinear_adaptive=best;selected.nonlinear_confirmed=avg>1.5*se?best:zero;}
  for(let [method,m] of Object.entries(selected)){let pred=T.map(d=>d.base+dot(m.w,d.f)),y=T.map(d=>d.base+d.truth),v=summarizeGain(m.w,Q),f=nonlinear(m),actual=T.map(f),actual_mse=actual.reduce((s,p,i)=>s+(p-y[i])**2,0)/T.length;rows.push({seed:seed+28,task,method,chosen:m.name,cost:m.cost,test_mse:loss(m.w,T,true),test_pearson:correlation(pred,y),actual_mse,actual_pearson:correlation(actual,y),confirm_gain:v.m,confirm_se:v.se,accepted:+(m.cost>0)});}
 }
}
return {rows,counts:{initial:500,discovery:600,validation:240,confirmation:360,test:1200}};
}
const fs=require("fs");const r=experiment([fs.readFileSync(process.argv[2],"utf8")],Number(process.argv[3]||6));const keys=Object.keys(r.rows[0]);console.error(JSON.stringify(r.counts));console.log(keys.join("\t")+"\n"+r.rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
