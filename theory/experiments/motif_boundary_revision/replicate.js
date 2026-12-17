'use strict';
// Reproduce with node experiment.js > results.json
function experiment(){
const L=5,S=4**L,J=4,N=10000,gate=[false,true,false,true],grid=[.05,.15,.3,.5,.75,1],methods=['old_frozen','old_polished','one_pass_fixed','one_pass_joint','broad_joint','residual_frozen','residual_new_polished','reversible','holistic_restart','validated_reversible','oracle'];
const digits=Array.from({length:L},(_,k)=>Uint8Array.from({length:S},(_,i)=>(i>>(2*k))&3));
function rng(seed){let x=seed>>>0;x=Math.imul(x^(x>>>16),0x45d9f3b);x=Math.imul(x^(x>>>16),0x45d9f3b);x=(x^(x>>>16))>>>0;return()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return(x+.5)/4294967296}}
function normal(r){return Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r())}
function core(i){return Array.from({length:L},(_,k)=>Array.from({length:4},(_,a)=>a===digits[k][i]?1:.25))}
function scores(w){let v=new Float64Array(S).fill(1);for(let k=0;k<L;k++)for(let i=0;i<S;i++)v[i]*=w[k][digits[k][i]];return v}
function conv(x,m=.25){let a=Float64Array.from(x);for(let k=0;k<L;k++){const b=new Float64Array(S),bit=4**k;for(let i=0;i<S;i++){const base=i-digits[k][i]*bit;let sum=0;for(let j=0;j<4;j++)sum+=a[base+j*bit];b[i]=(1-m)*a[i]+m*sum}a=b}return a}
function heads(A,u,v){let loss=0,H=[];for(let j=0;j<J;j++){const {n,h,sy,sy2,num}=A[j];let a=0,b=0,c=0,d=0,e=0,f=0,g=0;const on=gate[j]&&v!==null;for(let i=0;i<S;i++){const x=u[i],z=on?v[i]:0,nn=n[i];a+=nn*x;b+=nn*z;c+=nn*x*x;d+=nn*z*z;e+=nn*x*z;f+=h[i]*x;g+=h[i]*z}
const C=c-a*a/num+.01,D=d-b*b/num+.01,E=e-a*b/num,F=f-a*sy/num,G=g-b*sy/num,det=C*D-E*E;
const bu=(F*D-E*G)/det,bv=on?(G*C-E*F)/det:0,inter=(sy-bu*a-bv*b)/num;
loss+=(sy2-sy*sy/num-2*(bu*F+bv*G)+bu*bu*(C-.01)+bv*bv*(D-.01)+2*bu*bv*E)/num/J;
H.push([inter,bu,bv])}return{loss,H}}
function propose(A,old=null,which=0,top=1){const v=old?scores(old):null,fit=v?heads(A,v,null):null;const rank=new Float64Array(S);for(let j=0;j<J;j++){if(which===1&&!gate[j])continue;const {n,h,sy,num}=A[j];let sumv=0,v2=0;const residual=new Float64Array(S),nv=new Float64Array(S);
for(let i=0;i<S;i++){if(v){sumv+=n[i]*v[i];v2+=n[i]*v[i]*v[i];nv[i]=n[i]*v[i]}residual[i]=h[i]-n[i]*(v?fit.H[j][0]+fit.H[j][1]*v[i]:sy/num)}
const a=conv(n),b=conv(n,.25**2),c=conv(residual),d=v?conv(nv):null;for(let i=0;i<S;i++){let den=b[i]-a[i]**2/num;if(v)den-=(d[i]-a[i]*sumv/num)**2/Math.max(v2-sumv**2/num,.01);rank[i]+=c[i]**2/Math.max(den,.01)/num}}
return Array.from({length:S},(_,i)=>i).sort((a,b)=>rank[b]-rank[a]).slice(0,top).map(core)}
function clone(w){return w.map(x=>x.slice())}
function optimize(A,w0,w1,cycles,allowed=[0,1]){let w=[clone(w0),w1?clone(w1):null],v=w.map(x=>x?scores(x):null),best=heads(A,...v).loss,evals=1;for(let iter=0;iter<cycles;iter++){let change=0;for(const q of allowed){if(!w[q])continue;for(let k=0;k<L;k++)for(let b=0;b<4;b++){const orig=w[q][k][b],backup=v[q],candidate=new Float64Array(S);let bv=orig,bestv=backup;
for(const t of grid){if(t===orig)continue;for(let i=0;i<S;i++)candidate[i]=digits[k][i]===b?backup[i]*t/orig:backup[i];const loss=heads(A,q===0?candidate:v[0],q===1?candidate:v[1]).loss;evals++;if(loss<best-1e-10){best=loss;bv=t;bestv=Float64Array.from(candidate)}}
if(bv!==orig){change++;w[q][k][b]=bv;v[q]=bestv}}}if(!change)break}return{w,v,...heads(A,...v),evals}}
function fixed(A,w0,w1){const w=[w0,w1],v=w.map(x=>x?scores(x):null);return{w,v,...heads(A,...v),evals:1}}
function draw(r,p,truth){const A=[];for(let j=0;j<J;j++){const num=Math.round(N*p[j]),n=new Float64Array(S),h=new Float64Array(S);let sy=0,sy2=0;for(let k=0;k<num;k++){const i=Math.floor(r()*S),y=truth[j][i]+.7*normal(r);n[i]++;h[i]+=y;sy+=y;sy2+=y*y}A.push({n,h,sy,sy2,num})}return A}
function pred(m,j,i){return m.H[j][0]+m.H[j][1]*m.v[0][i]+(m.v[1]?m.H[j][2]*m.v[1][i]:0)}
function confirm(A,a,b){let gain=0,varsum=0;for(let j=0;j<J;j++)for(let i=0;i<S;i++){const x=pred(a,j,i),y=pred(b,j,i),d=y-x;gain+=2*A[j].h[i]*d+A[j].n[i]*(x*x-y*y);varsum+=4*.49*A[j].n[i]*d*d}return gain>2.326347874*Math.sqrt(varsum)}
function corr(a,b){if(!a)return 0;let sa=0,sb=0,aa=0,bb=0,ab=0;for(let i=0;i<S;i++){sa+=a[i];sb+=b[i];aa+=a[i]**2;bb+=b[i]**2;ab+=a[i]*b[i]}return (ab-sa*sb/S)/Math.sqrt((aa-sa*sa/S)*(bb-sb*sb/S))}
const rows=[],trace=[];
for(const condition of ['overlap','separated','null'])for(let seed=81600;seed<81612;seed++){
const r=rng(seed),p=Array.from({length:J},(_,j)=>(j+1)**-1.3);let ps=p.reduce((a,b)=>a+b);p.forEach((x,j)=>p[j]=x/ps);
const c=Math.floor(r()*S),a=core(c),b=core(c);for(let k=0;k<L;k++){for(let l=0;l<4;l++)if(l!==digits[k][c]){a[k][l]=grid[Math.floor(r()*4)];b[k][l]=grid[Math.floor(r()*4)]}}
for(let k=0;k<(condition==='separated'?3:1);k++){const pos=(seed+k)%L,orig=digits[pos][c],alt=(orig+1+Math.floor(r()*3))%4;b[pos][orig]=.05;b[pos][alt]=1}
const u=scores(a),v=scores(b),amp=condition==='null'?0:2.5;const truth=p.map((_,j)=>Float64Array.from(u,(x,i)=>7*x+(gate[j]?amp*v[i]:0)));
const A=draw(r,p,truth),B=draw(r,p,truth),C=draw(r,p,truth);
const raw=propose(A,null,0,4),rawNew=propose(A,null,1,4),old=fixed(A,raw[0],null),polish=optimize(A,raw[0],null,3,[0]);
const fixedOne=fixed(A,raw[0],rawNew[0]),joint=optimize(A,raw[0],rawNew[0],9);
let best=null;for(const x of raw)for(const y of rawNew){const f=fixed(A,x,y);if(!best||f.loss<best.loss)best=f}
const broad=optimize(A,...best.w,9);
const res=propose(A,polish.w[0],1,4);let residualBest=null;for(const y of res){const f=fixed(A,polish.w[0],y);if(!residualBest||f.loss<residualBest.loss)residualBest=f}
const newPolish=optimize(A,...residualBest.w,3,[1]),rewrite=optimize(A,...newPolish.w,3,[0,1]);
let holistic=null;for(let k=0;k<3;k++){const f=optimize(A,core(Math.floor(r()*S)),core(Math.floor(r()*S)),6);if(!holistic||f.loss<holistic.loss)holistic=f}
const accepted=confirm(B,polish,rewrite);const models={old_frozen:old,old_polished:polish,one_pass_fixed:fixedOne,one_pass_joint:joint,broad_joint:broad,residual_frozen:residualBest,residual_new_polished:newPolish,reversible:rewrite,holistic_restart:holistic,validated_reversible:accepted?rewrite:polish,oracle:fixed(A,a,condition==='null'?null:b)};
for(const [method,m] of Object.entries(models)){let risk=0,tail=0,mse=0;for(let j=0;j<J;j++){let e=0,te=C[j].sy2;for(let i=0;i<S;i++){const f=pred(m,j,i);e+=(f-truth[j][i])**2/S;te+=C[j].n[i]*f*f-2*C[j].h[i]*f}risk+=p[j]*e;if(gate[j])tail+=e/2;mse+=te/N}rows.push({condition,seed,method,risk,tail,test_mse:mse,old_corr:corr(m.v[0],u),new_corr:condition==='null'?null:corr(m.v[1],v),active_new:Number(m.v[1]!==null),evals:m.evals})}
if(seed===81600)trace.push({condition,truth:[a,b],initial:old.w,polished:polish.w,after_new:newPolish.w,rewritten:rewrite.w,accepted})
}
const groups={};for(const row of rows)(groups[row.condition+'|'+row.method]??=[]).push(row);
const summary=Object.entries(groups).map(([key,v])=>{const [condition,method]=key.split('|');return {condition,method,...Object.fromEntries(['risk','tail','test_mse','old_corr','new_corr','active_new','evals'].map(x=>[x,v[0][x]===null?null:v.reduce((s,r)=>s+r[x],0)/v.length]))}});
return{rows,summary,trace};
}
console.log(JSON.stringify(experiment()));
