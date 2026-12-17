function experiment(lo=26201,hi=26224){
 const d=24,R=4,K=6,J=48,se=.45,ns=[0,4,8,16,32,64,128],rows=[];
 function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
 function normrand(g){return Math.sqrt(-2*Math.log(g()))*Math.cos(2*Math.PI*g())}
 function dot(a,b){let z=0;for(let i=0;i<a.length;i++)z+=a[i]*b[i];return z}
 const norm=a=>Math.sqrt(dot(a,a)),unit=a=>{let z=norm(a);return a.map(x=>x/z)},mat=n=>Array.from({length:n},()=>Array(n).fill(0));
 function orth(v,U){let a=v.slice();for(let q of U){let s=dot(a,q);a=a.map((x,i)=>x-s*q[i])}return a}
 function combine(U,a){return Array.from({length:d},(_,i)=>U.reduce((s,u,j)=>s+u[i]*a[j],0))}
 function cov(Z){let C=mat(d);for(let z of Z)for(let i=0;i<d;i++)for(let j=0;j<=i;j++)C[i][j]+=z[i]*z[j]/Z.length;for(let i=0;i<d;i++)for(let j=0;j<i;j++)C[j][i]=C[i][j];return C}
 function eig(M){let A=M.map(x=>x.slice()),V=mat(d);for(let i=0;i<d;i++)V[i][i]=1;
  for(let sweep=0;sweep<40;sweep++){let mx=0;for(let p=0;p<d;p++)for(let q=p+1;q<d;q++){let x=A[p][q];mx=Math.max(mx,Math.abs(x));if(Math.abs(x)<1e-12)continue;
   let ang=.5*Math.atan2(2*x,A[q][q]-A[p][p]),c=Math.cos(ang),s=Math.sin(ang),a=A[p][p],b=A[q][q];
   A[p][p]=c*c*a-2*c*s*x+s*s*b;A[q][q]=s*s*a+2*c*s*x+c*c*b;A[p][q]=A[q][p]=0;
   for(let k=0;k<d;k++){if(k!==p&&k!==q){let u=A[k][p],v=A[k][q];A[k][p]=A[p][k]=c*u-s*v;A[k][q]=A[q][k]=s*u+c*v}let u=V[k][p],v=V[k][q];V[k][p]=c*u-s*v;V[k][q]=s*u+c*v}
  }if(mx<1e-10)break}
  return Array.from({length:d},(_,i)=>({value:A[i][i],u:V.map(v=>v[i])})).sort((a,b)=>b.value-a.value)}
 function solve(A,b){let n=b.length,L=mat(n);for(let i=0;i<n;i++)for(let j=0;j<=i;j++){let v=A[i][j];for(let k=0;k<j;k++)v-=L[i][k]*L[j][k];if(i===j){if(v<=0)throw Error("nonpositive");L[i][j]=Math.sqrt(v)}else L[i][j]=v/L[j][j]}
 let z=Array(n).fill(0),x=z.slice();for(let i=0;i<n;i++){let v=b[i];for(let j=0;j<i;j++)v-=L[i][j]*z[j];z[i]=v/L[i][i]}for(let i=n-1;i>=0;i--){let v=z[i];for(let j=i+1;j<n;j++)v-=L[j][i]*x[j];x[i]=v/L[i][i]}return x}
 let edges=[];for(let i=0;i<K;i++)for(let off=0;off<3;off++)edges.push([i,K+(i+off)%K]);let target=[0,K+3];
 const edgeDot=(a,b)=>Number(a[0]===b[0])+Number(a[1]===b[1]);
 function graph(es,tar,v){let A=es.map((a,i)=>es.map((b,j)=>v*edgeDot(a,b)+(i===j?se*se:0))),h=es.map(a=>v*edgeDot(a,tar)),w=solve(A,h);return {w,var:2*v-dot(w,h)}}
 function predictVec(W,w){return Array.from({length:d},(_,i)=>W.reduce((s,z,j)=>s+w[j]*z[i],0))}
 const mainGraph=graph(edges,target,.5);
 const loo=edges.map((e,i)=>graph(edges.filter((_,j)=>j!==i),e,.5));
 let identity=Array.from({length:d},(_,i)=>Array.from({length:d},(_,j)=>Number(i===j)));
 function makeBank(U,W,privateVar=0){let pred=predictVec(W,mainGraph.w);return {U,mean:U.map(u=>dot(u,pred)),vars:Array(U.length).fill(mainGraph.var),privateVar}}
 // Same rank throughout. Split the old subspace into supported retained directions
 // and new directions in its orthogonal complement, or use continuous PCA shrinkage.
 function partialOptions(W,old){
  let O=W.map(z=>combine(old,old.map(u=>dot(u,z)))),N=W.map((z,i)=>z.map((v,j)=>v-O[i][j]));
  let a=eig(cov(O)).slice(0,R).map(v=>v.u),b=eig(cov(N)).slice(0,R).map(v=>v.u);
  return Array.from({length:R+1},(_,k)=>[...a.slice(0,k),...b.slice(0,R-k)])
 }
 function shrinkOptions(W,old){
  let C=cov(W),P=mat(d);for(let u of old)for(let i=0;i<d;i++)for(let j=0;j<d;j++)P[i][j]+=u[i]*u[j];
  return [0,.25,.5,1,2,4].map(t=>eig(C.map((a,i)=>a.map((v,j)=>v+t*P[i][j]))).slice(0,R).map(v=>v.u)).concat([old])
 }
 function fullBank(W,E){let U=E.map(z=>z.u),means=[],vars=[];for(let z of E){let v=Math.max(.025,(z.value-se*se)/2),g=graph(edges,target,v);means.push(dot(z.u,predictVec(W,g.w)));vars.push(g.var)}return {U,mean:means,vars,privateVar:0}}
 function targetFit(G,h,b){let U=b.U,n=U.length;if(b.privateVar){let P=mat(d),v=b.privateVar;for(let i=0;i<d;i++)P[i][i]=1/v;for(let k=0;k<n;k++)for(let i=0;i<d;i++)for(let j=0;j<d;j++)P[i][j]+=(1/b.vars[k]-1/v)*U[k][i]*U[k][j];let pr=combine(U,b.mean.map((m,i)=>m/b.vars[i]));return solve(G.map((a,i)=>a.map((x,j)=>x+P[i][j])),h.map((x,i)=>x+pr[i]))}
 let GU=U.map(u=>G.map(v=>dot(v,u))),A=U.map((u,i)=>U.map((v,j)=>dot(u,GU[j])+(i===j?1/b.vars[i]:0))),z=U.map((u,i)=>dot(u,h)+b.mean[i]/b.vars[i]);return combine(U,solve(A,z))}
 const risk=(a,b)=>a.reduce((s,v,i)=>s+(v-b[i])**2,0);
 // Ground one node in an incidence Laplacian to compute effective resistance.
 let L=mat(2*K-1);for(let [a,b] of edges){if(a<L.length)L[a][a]++;if(b<L.length)L[b][b]++;if(a<L.length&&b<L.length){L[a][b]--;L[b][a]--}}
 let hR=Array(L.length).fill(0);hR[target[0]]=1;hR[target[1]]=-1;
 const resistance=dot(hR,solve(L,hR));
 for(let seed=lo;seed<=hi;seed++){
  let g=rng(seed),gauss=()=>normrand(g),vec=()=>Array.from({length:d},gauss),truth=[];
  for(let i=0;i<6;i++)truth.push(unit(orth(vec(),truth)));
  let Uold=truth.slice(0,4),Urev=[truth[0],truth[1],truth[4],truth[5]];
  let singles=Array.from({length:J},()=>combine(Uold,Array.from({length:R},gauss)).map(v=>v+.25*gauss()));
  let old=eig(cov(singles)).slice(0,R).map(v=>v.u),node=Array.from({length:2*K},()=>Array.from({length:R},()=>gauss()/Math.sqrt(2)));
  let noise=edges.map(()=>vec().map(v=>v*se)),privateRaw=vec(),X=Array.from({length:128},vec),eps=Array.from({length:128},gauss);
  const cached={};
  for(let scenario of ["stable","revised","private"]){
   let key=scenario==="stable"?"stable":"revised",U=key==="stable"?Uold:Urev;
   if(!cached[key]){
    let W=edges.map(([a,b],i)=>combine(U,node[a].map((v,k)=>v+node[b][k])).map((v,k)=>v+noise[i][k]));
    let E=eig(cov(W)),rev=E.slice(0,R).map(v=>v.u),lOld=0,lNew=0,lp=Array(R+2).fill(0),ls=Array(7).fill(0);
    for(let i=0;i<edges.length;i++){
     let w=W.filter((_,j)=>j!==i),pr=predictVec(w,loo[i].w),e=eig(cov(w)).slice(0,R).map(v=>v.u);
     lOld+=risk(combine(old,old.map(u=>dot(u,pr))),W[i]);lNew+=risk(combine(e,e.map(u=>dot(u,pr))),W[i]);
     partialOptions(w,old).concat([e]).forEach((U,j)=>lp[j]+=risk(combine(U,U.map(u=>dot(u,pr))),W[i]));
     shrinkOptions(w,old).forEach((U,j)=>ls[j]+=risk(combine(U,U.map(u=>dot(u,pr))),W[i]))
    }
    let choose=lNew<lOld;let adapt=choose?rev:old;
    let pk=lp.indexOf(Math.min(...lp)),sk=ls.indexOf(Math.min(...ls));let part=partialOptions(W,old).concat([rev])[pk],shrink=shrinkOptions(W,old)[sk];
    let vIso=.5*R/d,isoG=graph(edges,target,vIso),isoPred=predictVec(W,isoG.w);
    cached[key]={W,E,rev,choose,adapt,lOld,lNew,pk,sk,lp,ls,banks:{partial:makeBank(part,W),partial_hybrid:makeBank(part,W,.025),shrink_pca:makeBank(shrink,W),shrink_hybrid:makeBank(shrink,W,.025),frozen:makeBank(old,W),revised_pca:makeBank(rev,W),adaptive:makeBank(adapt,W),hybrid:makeBank(adapt,W,.025),oracle_span:makeBank(U,W),graph_isotropic:{U:identity,mean:isoPred,vars:Array(d).fill(isoG.var),privateVar:0},graph_covariance:fullBank(W,E)}}
   }
   let c=cached[key],q=scenario==="private"?4:0,base=combine(U,node[target[0]].map((v,k)=>v+node[target[1]][k])),pu=unit(orth(privateRaw,U)),beta=base.map((v,i)=>v+Math.sqrt(q)*pu[i]),y=X.map((x,i)=>dot(x,beta)+eps[i]);
   let banks={...c.banks,target_ridge:{U:identity,mean:Array(d).fill(0),vars:Array(d).fill((R+q)/d),privateVar:0}};
   let lost={frozen:risk(beta,combine(old,old.map(u=>dot(u,beta)))),revised:risk(beta,combine(c.rev,c.rev.map(u=>dot(u,beta)))),adaptive:risk(beta,combine(c.adapt,c.adapt.map(u=>dot(u,beta))))};
   let G=mat(d),h=Array(d).fill(0),k=0;
   for(let n of ns){for(;k<n;k++){let x=X[k];for(let i=0;i<d;i++){h[i]+=x[i]*y[k];for(let j=0;j<d;j++)G[i][j]+=x[i]*x[j]}}
    let risks=Object.fromEntries(Object.entries(banks).map(([name,b])=>[name,risk(targetFit(G,h,b),beta)]));
    rows.push({seed,scenario,n,chooseRevised:c.choose,partialChoice:c.pk,shrinkChoice:c.sk,looPartial:c.lp,looShrink:c.ls,looOld:c.lOld,looNew:c.lNew,lost,risk:risks});
   }
  }
 }
 return {config:{d,R,K,J,se,ns,lo,hi,edges,target,resistance,shortestPath:3},rows};
}
console.log(JSON.stringify(experiment(Number(process.argv[2]||26201),Number(process.argv[3]||26224)),null,2));
