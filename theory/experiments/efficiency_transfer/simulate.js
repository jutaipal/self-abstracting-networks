function experiment(lo=25001,hi=25048){
 const d=32,r=4,J=48,tau=.25,ns=[4,8,16,32,64,128,256],qs=[0,.5,4],rows=[];
 function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
 function normal(g){return Math.sqrt(-2*Math.log(g()))*Math.cos(2*Math.PI*g())}
 const dot=(a,b)=>{let v=0;for(let i=0;i<a.length;i++)v+=a[i]*b[i];return v};
 const norm=a=>Math.sqrt(dot(a,a));
 const unit=a=>{let z=norm(a);return a.map(x=>x/z)};
 function orth(v,U){let a=v.slice();for(let q of U){let s=dot(a,q);a=a.map((x,i)=>x-s*q[i])}return a}
 function mat(n){return Array.from({length:n},()=>Array(n).fill(0))}
 function cov(Z){let C=mat(d);for(let z of Z)for(let i=0;i<d;i++)for(let j=0;j<=i;j++)C[i][j]+=z[i]*z[j]/Z.length;for(let i=0;i<d;i++)for(let j=0;j<i;j++)C[j][i]=C[i][j];return C}
 function eig(M){let A=M.map(x=>x.slice()),V=mat(d);for(let i=0;i<d;i++)V[i][i]=1;
  for(let sweep=0;sweep<50;sweep++){let mx=0;for(let p=0;p<d;p++)for(let q=p+1;q<d;q++){let x=A[p][q];mx=Math.max(mx,Math.abs(x));if(Math.abs(x)<1e-12)continue;
   let ang=.5*Math.atan2(2*x,A[q][q]-A[p][p]),c=Math.cos(ang),s=Math.sin(ang),a=A[p][p],b=A[q][q];
   A[p][p]=c*c*a-2*c*s*x+s*s*b;A[q][q]=s*s*a+2*c*s*x+c*c*b;A[p][q]=A[q][p]=0;
   for(let k=0;k<d;k++){if(k!==p&&k!==q){let u=A[k][p],v=A[k][q];A[k][p]=A[p][k]=c*u-s*v;A[k][q]=A[q][k]=s*u+c*v}
     let u=V[k][p],v=V[k][q];V[k][p]=c*u-s*v;V[k][q]=s*u+c*v;}
  }if(mx<1e-10)break}
  return Array.from({length:d},(_,i)=>({value:A[i][i],u:V.map(v=>v[i])})).sort((a,b)=>b.value-a.value)
 }
 function anchors(Z){let U=[],R=Z.map(v=>v.slice());for(let k=0;k<r;k++){let best=null;for(let z of R){if(norm(z)<1e-9)continue;let u=unit(z),score=0;for(let v of R)score+=dot(v,u)**2;if(!best||score>best.score)best={u,score}}U.push(best.u);R=R.map(v=>orth(v,[best.u]))}return U}
 function solve(A,b){let n=b.length,L=mat(n);for(let i=0;i<n;i++)for(let j=0;j<=i;j++){let v=A[i][j];for(let k=0;k<j;k++)v-=L[i][k]*L[j][k];if(i===j){if(v<=0)throw Error("nonpositive");L[i][j]=Math.sqrt(v)}else L[i][j]=v/L[j][j]}
 let z=Array(n).fill(0),x=z.slice();for(let i=0;i<n;i++){let v=b[i];for(let j=0;j<i;j++)v-=L[i][j]*z[j];z[i]=v/L[i][i]}for(let i=n-1;i>=0;i--){let v=z[i];for(let j=i+1;j<n;j++)v-=L[j][i]*x[j];x[i]=v/L[i][i]}return x}
 function combine(U,a){return Array.from({length:d},(_,i)=>U.reduce((s,u,j)=>s+u[i]*a[j],0))}
 function subfit(G,h,U){let GU=U.map(u=>G.map(v=>dot(v,u))),A=U.map((u,i)=>U.map((v,j)=>dot(u,GU[j])+(i===j?1:0))),b=U.map(u=>dot(u,h));return combine(U,solve(A,b))}
 function precision(U,v0,vs){let P=mat(d);for(let i=0;i<d;i++)P[i][i]=1/v0;for(let j=0;j<U.length;j++){let u=U[j],s=1/vs[j]-1/v0;for(let i=0;i<d;i++)for(let k=0;k<d;k++)P[i][k]+=s*u[i]*u[k]}return P}
 function fullfit(G,h,P){return solve(G.map((a,i)=>a.map((v,j)=>v+P[i][j])),h)}
 const risk=(a,b)=>a.reduce((s,v,i)=>s+(v-b[i])**2,0);
 for(let seed=lo;seed<=hi;seed++){
  let g=rng(seed),gauss=()=>normal(g),vec=()=>Array.from({length:d},gauss),U=[];
  for(let k=0;k<r;k++)U.push(unit(orth(vec(),U)));
  let Z=Array.from({length:J},()=>combine(U,Array.from({length:r},gauss)).map(v=>v+tau*gauss()));
  let A=anchors(Z),ev=eig(cov(Z)),P=ev.slice(0,r).map(v=>v.u),allE=ev.map(v=>v.u);
  let covP=precision(allE,.025,ev.map(v=>Math.max(.025,v.value-tau*tau)));
  let hyb=precision(P,.025,Array(r).fill(1));
  let shared=combine(U,Array.from({length:r},gauss)),privateU=unit(orth(vec(),U)),X=Array.from({length:256},vec),noise=Array.from({length:256},gauss);
  let orthoError=Math.max(...P.flatMap((u,i)=>P.map((v,j)=>Math.abs(dot(u,v)-(i===j?1:0)))));
  if(orthoError>1e-7)throw Error("bad eigenspace");
  for(let q of qs){let beta=shared.map((v,i)=>v+Math.sqrt(q)*privateU[i]),y=X.map((x,i)=>dot(x,beta)+noise[i]),G=mat(d),h=Array(d).fill(0),k=0;
   let iso=precision([], (r+q)/d,[]),hybOracle=q?precision(P,q/(d-r),Array(r).fill(1)):null;
   let lost={anchor:dot(orth(beta,A),orth(beta,A)),reconstructed:dot(orth(beta,P),orth(beta,P)),oracle:dot(orth(beta,U),orth(beta,U))};
   for(let n of ns){for(;k<n;k++){let x=X[k];for(let i=0;i<d;i++){h[i]+=x[i]*y[k];for(let j=0;j<d;j++)G[i][j]+=x[i]*x[j]}}
    let b={frozen_anchor:subfit(G,h,A),reconstructed_pca:subfit(G,h,P),oracle_span:subfit(G,h,U),target_ridge:fullfit(G,h,iso),hybrid_fixed:fullfit(G,h,hyb),source_covariance:fullfit(G,h,covP),hybrid_oracle_q:q?fullfit(G,h,hybOracle):subfit(G,h,P)};
    rows.push({seed,q,n,lost,risk:Object.fromEntries(Object.entries(b).map(([k,v])=>[k,risk(v,beta)]))})
   }
  }
 }
 let g=rng(123),execution=[];
 for(let [D,R,T] of [[32,4,48],[256,8,64],[1024,16,128]]){
  let U=Array.from({length:R},()=>Array.from({length:D},()=>normal(g))),A=Array.from({length:T},()=>Array.from({length:R},()=>normal(g))),x=Array.from({length:D},()=>normal(g));
  let B=A.map(a=>Array.from({length:D},(_,i)=>a.reduce((s,v,j)=>s+v*U[j][i],0)));
  let count=0;function mac(a,b){let z=0;for(let i=0;i<a.length;i++){z+=a[i]*b[i];count++}return z}
  let dense=B.map(b=>mac(b,x)),denseCount=count;count=0;let h=U.map(u=>mac(u,x)),fact=A.map(a=>mac(a,h)),factCount=count;
  execution.push({D,R,T,denseCount,factCount,maxAbsDiff:Math.max(...dense.map((v,i)=>Math.abs(v-fact[i]))),singleDense:D,singleFactor:R*(D+1)})
 }
 return {config:{d,r,J,tau,ns,qs,lo,hi},rows,execution}
}
console.log(JSON.stringify(experiment(Number(process.argv[2]||25001),Number(process.argv[3]||25048)),null,2));
