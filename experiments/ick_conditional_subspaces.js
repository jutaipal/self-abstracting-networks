// Node.js, no dependencies. Run from repository root.
function experiment(seeds=16){
const D=6,P=6,L=D*D;
const vec=(n,f)=>Array.from({length:n},(_,i)=>f(i));
function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const rand=(r,n)=>vec(n,()=>normal(r)),dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s},mul=(a,c)=>a.map(x=>x*c),unit=a=>mul(a,1/(Math.sqrt(dot(a,a))||1)),outer=(a,b)=>a.flatMap(x=>b.map(y=>x*y)),sub=(a,b)=>a.map((x,i)=>x-b[i]),add=(a,b)=>a.map((x,i)=>x+b[i]),mean=a=>mul(a.reduce(add),1/a.length);
const mse=(a,b)=>{let s=0;for(let i=0;i<L;i++)s+=(a[i]-b[i])**2;return s/D};
function power(A,r){let u=unit(rand(r,A.length));for(let i=0;i<16;i++)u=unit(A.map(a=>dot(a,u)));return u}
function rankone(a,r){let A=vec(D,i=>a.slice(i*D,(i+1)*D)),u=power(vec(D,i=>vec(D,j=>dot(A[i],A[j]))),r),v=vec(D,j=>u.reduce((s,x,i)=>s+x*A[i][j],0));return outer(u,v)}
const gate=(z,g)=>+(dot(z,g.w)>g.t);
function model(base,gs){return {base,gs,f:z=>gs.reduce((a,g)=>gate(z,g)?add(a,g.a):a,base),cost:L+gs.length*(P+1+2*D-1)}}
function risk(m,data,key="obs"){let s=0;for(let d of data)s+=mse(m.f(d.z),d[key]);return s/data.length}
function dirs(data,R,r,learned){let ws=[];if(learned){let zbar=mean(data.map(d=>d.z)),rbar=mean(R),M=vec(P,i=>vec(L,j=>data.reduce((s,d,k)=>s+(d.z[i]-zbar[i])*(R[k][j]-rbar[j]),0)));let A=vec(P,i=>vec(P,j=>dot(M[i],M[j])));
for(let k=0;k<2;k++){let w=power(A,r);ws.push(w);let ev=dot(w,A.map(a=>dot(a,w)));A=A.map((a,i)=>a.map((v,j)=>v-ev*w[i]*w[j]));}}
while(ws.length<8)ws.push(unit(rand(r,P)));return ws}
function path(data,learned,r,oracle=[]){let m=model(mean(data.map(d=>d.obs)),[]),out=[m];for(let step=0;step<2;step++){
let R=data.map(d=>sub(d.obs,m.f(d.z))),ws=oracle.length?oracle:dirs(data,R,r,learned),best=null,bestLoss=Infinity;
for(let w of ws)for(let t of [0,1.15,-1.15]){let yes=[],no=[];for(let i=0;i<data.length;i++)(dot(data[i].z,w)>t?yes:no).push(R[i]);if(Math.min(yes.length,no.length)<4)continue;let a=rankone(sub(mean(yes),mean(no)),r),p=yes.length/data.length,c=add(mean(R),mul(a,-p));let candidate=model(add(m.base,c),[...m.gs,{w,t,a}]);let loss=risk(candidate,data);if(loss<bestLoss){best=candidate;bestLoss=loss}}
if(!best)break;m=best;out.push(m)}return out}
function select(path,val,n){return path.reduce((a,b)=>risk(a,val)+.15*a.cost/(n*D)<=risk(b,val)+.15*b.cost/(n*D)?a:b)}
function confirm(m,base,data){let dif=data.map(d=>mse(base.f(d.z),d.obs)-mse(m.f(d.z),d.obs)),a=dif.reduce((s,x)=>s+x,0)/dif.length,se=Math.sqrt(dif.reduce((s,x)=>s+(x-a)**2,0)/(dif.length*(dif.length-1)));return a>1.7*se?m:base}
// Linear ridge baseline on continuous context, using all output coordinates.
function linear(data){let X=data.map(d=>[1,...d.z]),m=P+1,n=X.length,A=vec(m,i=>[...vec(m,j=>X.reduce((s,x)=>s+x[i]*x[j],0)+(i===j?.1*n:0)),...vec(L,j=>X.reduce((s,x,k)=>s+x[i]*data[k].obs[j],0))]);for(let j=0;j<m;j++){let v=A[j][j];for(let k=j;k<m+L;k++)A[j][k]/=v;for(let i=0;i<m;i++)if(i!==j){let q=A[i][j];for(let k=j;k<m+L;k++)A[i][k]-=q*A[j][k]}}let B=A.map(a=>a.slice(m));return {gs:[],cost:m*L,f:z=>vec(L,j=>[1,...z].reduce((s,x,i)=>s+x*B[i][j],0))}}
let rows=[];
for(let seed=0;seed<seeds;seed++)for(let n of [48,120])for(let task of ["null","global","conditional","overlap","rare"])for(let noise of ["iid","rank1"]){
let r=rng(3173+seed*1009),w1=unit(rand(r,P)),w2=unit(add(mul(w1,.6),mul(unit(rand(r,P)),.8))),a=mul(outer(unit(rand(r,D)),unit(rand(r,D))),3.5),b=mul(outer(unit(rand(r,D)),unit(rand(r,D))),3),zero=vec(L,()=>0);
let truth=z=>task==="null"?zero:task==="global"?a:task==="conditional"?mul(a,+(dot(z,w1)>0)):task==="rare"?mul(a,+(dot(z,w1)>1.15)):add(mul(a,+(dot(z,w1)>0)),mul(b,+(dot(z,w2)>0)));
function sample(count){return vec(count,()=>{let z=rand(r,P),clean=truth(z),e=noise==="rank1"?mul(outer(unit(rand(r,D)),unit(rand(r,D))),6):zero;return {z,clean,obs:add(add(clean,e),mul(rand(r,L),.25))}})}
let train=sample(n),val=sample(40),check=sample(40),test=sample(128),base=model(mean(train.map(d=>d.obs)),[]),learned=select(path(train,true,rng(seed+7141)),val,n);
let models={global:base,linear:linear(train),random:select(path(train,false,rng(seed+7141)),val,n),learned,confirmed:confirm(learned,base,check),oracle:select(path(train,true,rng(seed+7141),[w1,w2]),val,n)};
for(let [method,m] of Object.entries(models))rows.push({seed,n,task,noise,method,rmse:Math.sqrt(risk(m,test,"clean")),gates:m.gs.length,cost:m.cost});
}return rows;
}
const rows=experiment(Number(process.argv[2]||16));
const keys=Object.keys(rows[0]);
console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
