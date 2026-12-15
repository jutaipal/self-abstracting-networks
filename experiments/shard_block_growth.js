// Node.js, dependency-free; node experiments/shard_bidirectional.js 16
function experiment(seeds=16){
const D=9,N=1<<D,P=10,B=128,pc=Uint8Array.from({length:N},(_,i)=>i.toString(2).replace(/0/g,"").length),M=Array.from({length:N},(_,i)=>i).filter(i=>pc[i]<=3);
function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const sign=(x,m)=>pc[x&m]%2?-1:1;
const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s};
function truth(task,p,r){let t=new Float64Array(N);
if(task==="overlap"){t[1]=.9;t[2]=-.8;t[5]=.7;t[6]=-.65;t[25]=.65}
if(task==="xor"){t[3]=1;t[28]=.8}
if(task==="rare"){for(let m of [1,5,9,13])t[m]=.4;t[2]=.6}
if(task==="switch"){t[1]=.9;t[2]=.6;t[p<5?5:9]=1}
if(task==="dense"){for(let m of M.filter(x=>pc[x]===2).slice(0,30))t[m]=.2*(r()<.5?-1:1)}
return t}
function batch(t,r){let x=new Uint16Array(B),y=new Float64Array(B),nz=1+Math.floor(r()*(N-1)),active=M.filter(m=>t[m]);for(let i=0;i<B;i++){x[i]=Math.floor(r()*N);y[i]=active.reduce((s,m)=>s+t[m]*sign(x[i],m),0)+normal(r)+.8*sign(x[i],nz)}return {x,y}}
function fwht(a){for(let h=1;h<N;h*=2)for(let i=0;i<N;i+=2*h)for(let j=i;j<i+h;j++){let v=a[j],w=a[j+h];a[j]=v+w;a[j+h]=v-w}return a}
function stats(b){let c=new Float64Array(N),s=new Float64Array(N);for(let i=0;i<B;i++){c[b.x[i]]++;s[b.x[i]]+=b.y[i]}return {c:fwht(c),s:fwht(s)}}
function accum(a,b,d){for(let i=0;i<N;i++){a.c[i]=d*a.c[i]+b.c[i];a.s[i]=d*a.s[i]+b.s[i]}}
function fit(st,ms,lambda=.02){let n=ms.length,A=ms.map((m,i)=>Float64Array.from({length:n+1},(_,j)=>j===n?st.s[m]/st.c[0]:st.c[m^ms[j]]/st.c[0]+(i===j&&m?lambda:0)));
for(let j=0;j<n;j++){let v=A[j][j];for(let k=j;k<=n;k++)A[j][k]/=v;for(let i=0;i<n;i++)if(i!==j){let q=A[i][j];for(let k=j;k<=n;k++)A[i][k]-=q*A[j][k]}}
return {ms,w:Float64Array.from(A,a=>a[n])}}
function pred(m,x){let s=0;for(let j=0;j<m.ms.length;j++)s+=m.w[j]*sign(x,m.ms[j]);return s}
function delta(a,b,v){let s=0,ss=0;for(let i=0;i<B;i++){let p=pred(a,v.x[i]),q=pred(b,v.x[i]),g=(v.y[i]-p)**2-(v.y[i]-q)**2;s+=g;ss+=g*g}return {mean:s/B,se:Math.sqrt(Math.max(0,ss-s*s/B)/(B*(B-1)))}}
function err(m,t){let a=t.slice();for(let j=0;j<m.ms.length;j++)a[m.ms[j]]-=m.w[j];return dot(a,a)}
function choose(st,m,one){let active=new Set(m.ms),best=null,score=-Infinity;for(let h of M){if(active.has(h))continue;if(one&&pc[h]>1&&!m.ms.some(p=>pc[p]===pc[h]-1&&(p&h)===p))continue;
let g=st.s[h]/st.c[0];for(let j=0;j<m.ms.length;j++)g-=m.w[j]*st.c[h^m.ms[j]]/st.c[0];let v=g*g/(1+.08*(pc[h]-1));if(v>score){best=h;score=v}}return best}
function denseFit(st){let n=M.length,x=new Float64Array(n),b=Float64Array.from(M,m=>st.s[m]/st.c[0]),r=b.slice(),p=r.slice(),rr=dot(r,r),A=M.map((m,i)=>Float64Array.from(M,(h,j)=>st.c[m^h]/st.c[0]+(i===j&&m?.15:0)));
for(let it=0;it<25&&rr>1e-14;it++){let q=Float64Array.from(A,a=>dot(a,p)),alpha=rr/dot(p,q);for(let i=0;i<n;i++){x[i]+=alpha*p[i];r[i]-=alpha*q[i]}let nr=dot(r,r);for(let i=0;i<n;i++)p[i]=r[i]+nr/rr*p[i];rr=nr}return {ms:M,w:x}}
let rows=[];
for(let seed=0;seed<seeds;seed++)for(let task of ["null","overlap","xor","rare","dense","switch"]){let r=rng(9817+(seed+16)*137),tr=rng(712+(seed+16)*17),fixed=truth(task,0,tr),methods=["jump","bidir_decay","block","block_decay","dense_ridge","dense_pruned","dense_decay","pruned_decay"],states=Object.fromEntries(methods.map(m=>[m,{st:{c:new Float64Array(N),s:new Float64Array(N)},ms:[0],added:0,removed:0}]));
for(let phase=0;phase<P;phase++){let t=task==="switch"?truth(task,phase,tr):fixed,train=batch(t,r),check=batch(t,r),s=stats(train),full;
for(let name of methods){let state=states[name],st=state.st;accum(st,s,name.endsWith("_decay")?.65:1);let model;
if(name==="dense_ridge"||name==="dense_decay"){full=denseFit(st);model=full}
else if(name==="dense_pruned"||name==="pruned_decay"){let order=full.ms.map((m,i)=>({m,v:Math.abs(full.w[i])})).filter(x=>x.m).sort((a,b)=>b.v-a.v),best=fit(st,[0]);for(let k of [1,2,4,8,16]){let q=fit(st,[0,...order.slice(0,k).map(x=>x.m)]),d=delta(best,q,check);if(d.mean>1.5*d.se+.002*(q.ms.length-best.ms.length))best=q}model=best}
else{let parent=fit(st,state.ms),can=choose(st,parent,false),best=parent,bestGain=0;
if(name.startsWith("block")){
let active=new Set(state.ms),order=M.filter(h=>!active.has(h)).map(h=>{let g=st.s[h]/st.c[0];for(let j=0;j<parent.ms.length;j++)g-=parent.w[j]*st.c[h^parent.ms[j]]/st.c[0];return {h,score:g*g/(1+.08*(pc[h]-1))}}).sort((a,b)=>b.score-a.score);
for(let k of [1,4,16,32]){if(order.length<k)continue;let q=fit(st,[...state.ms,...order.slice(0,k).map(x=>x.h)]),d=delta(parent,q,check),net=d.mean-.004*k;if(net>2.25*d.se&&net>bestGain){best=q;bestGain=net}}
}else if(can!==null){let q=fit(st,[...state.ms,can]),d=delta(parent,q,check);if(d.mean>1.5*d.se+.004){best=q;bestGain=d.mean}}
if((name.startsWith("bidir")||name.startsWith("block"))&&state.ms.length>1){let ix=parent.ms.map((m,i)=>({m,v:Math.abs(parent.w[i])})).filter(x=>x.m).sort((a,b)=>a.v-b.v)[0].m,q=fit(st,state.ms.filter(m=>m!==ix)),d=delta(parent,q,check);if(d.mean-d.se>-.015&&d.mean+.015>bestGain){best=q}}
state.added+=Math.max(0,best.ms.length-state.ms.length);state.removed+=Math.max(0,state.ms.length-best.ms.length);state.ms=best.ms;model=best}
rows.push({seed:seed+16,task,phase:phase+1,method:name,mse:err(model,t),features:model.ms.length-1,truth_features:model.ms.filter(m=>m&&t[m]!==0).length,false_features:model.ms.filter(m=>m&&t[m]===0).length,adds:state.added,removes:state.removed});
}}}return rows;
}
const rows=experiment(Number(process.argv[2]||16));const keys=Object.keys(rows[0]);console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
