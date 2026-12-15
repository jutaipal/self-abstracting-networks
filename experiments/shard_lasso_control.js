// Node.js, dependency-free; node experiments/shard_lasso_control.js 16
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

function lasso(st,check){
 let n=M.length,A=M.map(m=>Float64Array.from(M,h=>st.c[m^h]/st.c[0])),b=Float64Array.from(M,m=>st.s[m]/st.c[0]),w=new Float64Array(n),res=b.slice(),best=null,bestLoss=Infinity;
 for(let lambda of [.4,.2,.1,.05,.025]){
  for(let it=0;it<24;it++){let max=0;for(let j=0;j<n;j++){let v=res[j]+w[j]*A[j][j],z=j?Math.sign(v)*Math.max(0,Math.abs(v)-lambda)/A[j][j]:v/A[j][j],d=z-w[j];if(Math.abs(d)<1e-12)continue;w[j]=z;max=Math.max(max,Math.abs(d));for(let i=0;i<n;i++)res[i]-=A[j][i]*d}if(max<1e-5)break}
  let idx=Array.from(w.keys()).filter(i=>i===0||Math.abs(w[i])>1e-8),q={ms:idx.map(i=>M[i]),w:Float64Array.from(idx,i=>w[i])};let score=check.y.reduce((s,y,i)=>s+(y-pred(q,check.x[i]))**2,0)/B;
  if(score<bestLoss){best=q;bestLoss=score}
 }
 return best;
}
let rows=[];
for(let seed=0;seed<seeds;seed++)for(let task of ["null","overlap","xor","rare","dense","switch"]){let r=rng(9817+(seed+16)*137),tr=rng(712+(seed+16)*17),fixed=truth(task,0,tr),methods=["lasso","lasso_decay"],states=Object.fromEntries(methods.map(m=>[m,{st:{c:new Float64Array(N),s:new Float64Array(N)},ms:[0],added:0,removed:0}]));
for(let phase=0;phase<P;phase++){let t=task==="switch"?truth(task,phase,tr):fixed,train=batch(t,r),check=batch(t,r),s=stats(train),full;
for(let name of methods){let state=states[name],st=state.st;accum(st,s,name.endsWith("_decay")?.65:1);let model;
model=lasso(st,check);
rows.push({seed:seed+16,task,phase:phase+1,method:name,mse:err(model,t),features:model.ms.length-1,truth_features:model.ms.filter(m=>m&&t[m]!==0).length,false_features:model.ms.filter(m=>m&&t[m]===0).length,adds:state.added,removes:state.removed});
}}}return rows;
}
const rows=experiment(Number(process.argv[2]||16));const keys=Object.keys(rows[0]);console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
