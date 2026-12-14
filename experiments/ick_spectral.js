// Node.js. node experiments/ick_spectral.js > results/ick_spectral.tsv
function experiment(){
const d=16;
function rng(s){return ()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)+.5)/4294967296}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
const zeros=()=>Array.from({length:d},()=>Array(d).fill(0));
const eye=()=>zeros().map((a,i)=>a.map((_,j)=>+(i===j)));
const dot=(a,b)=>a.reduce((s,v,j)=>s+v*b[j],0);
const mv=(A,x)=>A.map(a=>dot(a,x));
const norm=A=>A.reduce((s,a)=>s+dot(a,a),0);
function inverse(A){
 let B=A.map((a,i)=>[...a,...eye()[i]]);
 for(let i=0;i<d;i++){let p=i;for(let j=i+1;j<d;j++)if(Math.abs(B[j][i])>Math.abs(B[p][i]))p=j;[B[p],B[i]]=[B[i],B[p]];let u=B[i][i];for(let j=0;j<2*d;j++)B[i][j]/=u;for(let k=0;k<d;k++)if(k!==i){let v=B[k][i];for(let j=0;j<2*d;j++)B[k][j]-=v*B[i][j]}}
 return B.map(a=>a.slice(d));
}
function eig(A){
 A=A.map(a=>a.slice());let V=eye();
 for(let it=0;it<d*d*30;it++){
  let p=0,q=1;for(let i=0;i<d;i++)for(let j=i+1;j<d;j++)if(Math.abs(A[i][j])>Math.abs(A[p][q])){p=i;q=j}
  if(Math.abs(A[p][q])<1e-10)break;
  let t=.5*Math.atan2(2*A[p][q],A[q][q]-A[p][p]),c=Math.cos(t),s=Math.sin(t);
  let u=A[p][p],v=A[q][q],w=A[p][q];
  A[p][p]=c*c*u-2*c*s*w+s*s*v;A[q][q]=s*s*u+2*c*s*w+c*c*v;A[p][q]=A[q][p]=0;
  for(let k=0;k<d;k++){if(k!==p&&k!==q){let a=A[k][p],b=A[k][q];A[k][p]=A[p][k]=c*a-s*b;A[k][q]=A[q][k]=s*a+c*b}let a=V[k][p],b=V[k][q];V[k][p]=c*a-s*b;V[k][q]=s*a+c*b}
 }
 return Array.from({length:d},(_,i)=>({v:V.map(a=>a[i]),e:A[i][i]})).sort((a,b)=>a.e-b.e);
}
function projector(vs){let P=zeros();for(let v of vs)for(let i=0;i<d;i++)for(let j=0;j<d;j++)P[i][j]+=v[i]*v[j];return P}
function fit(X,Y,noise){
 let G=zeros(),H=zeros();for(let k=0;k<X.length;k++){let x=X[k],y=Y[k];for(let i=0;i<d;i++)for(let j=0;j<d;j++){G[i][j]+=x[i]*x[j];H[i][j]+=y[i]*x[j]}}
 const Gi=inverse(G.map((a,i)=>a.map((v,j)=>v+(i===j?noise:0))));
 return H.map(a=>Gi.map(b=>dot(a,b)));
}
const hub=e=>Math.abs(e)<=1?.5*e*e:Math.abs(e)-.5;
let rows=[];
for(let seed=0;seed<24;seed++)for(let n of [64,512])for(let task of ["null","rank2","rank4","scale","dense"]){
 const r=rng(21991+seed*179),vs=[];
 for(let k=0;k<4;k++){let v=Array.from({length:d},()=>normal(r));for(let u of vs){let a=dot(v,u);v=v.map((w,i)=>w-a*u[i])}let z=Math.sqrt(dot(v,v));vs.push(v.map(w=>w/z))}
 let truth=task==="rank2"||task==="rank4"?projector(vs.slice(0,task==="rank2"?2:4)).map(a=>a.map(v=>-v)):task==="scale"?eye().map(a=>a.map(v=>-.55*v)):task==="dense"?zeros().map(a=>a.map(()=>.6*normal(r)/Math.sqrt(d))):zeros();
 function data(n){let X=[],Y=[];for(let k=0;k<n;k++){let x=Array.from({length:d},()=>normal(r)),u=mv(truth,x),bad=r()<.2;X.push(x);Y.push(u.map(v=>v+.25*normal(r)+(bad?2.5*normal(r):0)))}return [X,Y]}
 const [X,Y]=data(n),[V,Z]=data(128),W=fit(X,Y,2);
 let C=[{name:"retain",A:zeros(),rank:0,cost:0}];
 let scale=X.reduce((s,x,k)=>s+dot(x,Y[k]),0)/X.reduce((s,x)=>s+dot(x,x),0);
 C.push({name:"calibration",A:eye().map(a=>a.map(v=>scale*v)),rank:d,cost:1});
 let E=eig(W.map((a,i)=>a.map((v,j)=>(v+W[j][i])/2)));
 for(let rank of [1,2,3,4,6,8,12,16]){
  let P=projector(E.slice(0,rank).map(a=>a.v)),px=X.map(x=>mv(P,x));
  let a=px.reduce((s,x,k)=>s+dot(x,Y[k]),0)/px.reduce((s,x)=>s+dot(x,x),0);
  for(let [name,v,extra] of [["veto",-1,0],["reverse",-2,0],["free",a,1]])C.push({name:`${name}${rank}`,A:P.map(a=>a.map(w=>v*w)),rank,cost:rank*(d-rank)+extra+2});
 }
 for(let ridge of [2,16,64,256])C.push({name:`dense${ridge}`,A:fit(X,Y,ridge),rank:d,cost:d*d});
 for(let c of C){c.val=avg(V.map((x,k)=>avg(mv(c.A,x).map((u,i)=>hub(Z[k][i]-u)))));c.rmse=Math.sqrt(norm(c.A.map((a,i)=>a.map((v,j)=>v-truth[i][j])))/d)}
 for(let method of ["retain","dense","rank_cv","all_cv","complexity"]){
  let pool=method==="retain"?C.slice(0,1):method==="dense"?C.filter(c=>c.name.startsWith("dense")):method==="rank_cv"?C.filter(c=>c.name==="retain"||(!c.name.startsWith("dense")&&c.rank<=4)):C;
  let score=c=>c.val+(method==="complexity"?.6*c.cost/(n*d):0);
  let q=pool.reduce((a,b)=>score(a)<=score(b)?a:b);
  rows.push({seed,n,task,method,rmse:q.rmse,rank:q.rank,cost:q.cost,selected:q.name});
 }
}
return rows;
}
const rows=experiment(),keys=Object.keys(rows[0]);
console.log(keys.join('\t')+'\n'+rows.map(r=>keys.map(k=>typeof r[k]==='number'?Number(r[k].toFixed(6)):r[k]).join('\t')).join('\n'));
