function experiment(lo=26501,hi=26508){
 const d=24,r=4,K=6,sd=.35,ns=[0,4,16,64,128],rows=[];
 const pairs=[];for(let i=0;i<K;i++)for(let j=i+1;j<K;j++)pairs.push([i,j]);
 const terms=[0,...Array.from({length:K},(_,i)=>1<<i),...pairs.map(([i,j])=>(1<<i)|(1<<j))],N=terms.length;
 const pop=x=>x.toString(2).replace(/0/g,"").length,held=Array.from({length:1<<K},(_,i)=>i).filter(x=>[3,4].includes(pop(x))),target=7;
 const lists=terms.map(m=>terms.map((t,j)=>(m&t)===t?j:-1).filter(j=>j>=0));
 const zp=()=>Array(d).fill(0),mat=n=>Array.from({length:n},()=>Array(n).fill(0));
 function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
 const normal=g=>Math.sqrt(-2*Math.log(g()))*Math.cos(2*Math.PI*g());
 function dot(a,b){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s}
 const risk=(a,b)=>a.reduce((s,x,i)=>s+(x-b[i])**2,0),unit=a=>{let n=Math.sqrt(dot(a,a));return a.map(x=>x/n)};
 function orth(v,U){let a=v.slice();for(let u of U){let s=dot(a,u);a=a.map((x,i)=>x-s*u[i])}return a}
 function combine(U,a){return Array.from({length:d},(_,i)=>U.reduce((s,u,j)=>s+u[i]*a[j],0))}
 const project=(x,U)=>combine(U,U.map(u=>dot(u,x)));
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
 function predict(B,m){let z=zp();for(let j=0;j<N;j++)if((m&terms[j])===terms[j])for(let k=0;k<d;k++)z[k]+=B[j][k];return z}
 function contrast(W){return pairs.map(([i,j],a)=>W[K+1+a].map((v,k)=>v-W[i+1][k]-W[j+1][k]+W[0][k]))}
 function prior(floor,U=[],vars=[]){return {floor,U,vars}}
 function bank(U,v=.48){return prior(0,U,Array(U.length).fill(v))}
 function applyV(x,p){let z=x.map(v=>v*p.floor);for(let j=0;j<p.U.length;j++){let u=p.U[j],a=(p.vars[j]-p.floor)*dot(u,x);for(let k=0;k<d;k++)z[k]+=a*u[k]}return z}
 // Dual exact Gaussian-ridge system: (H V H^T + noise I) z = observations.
 // Matrix-free conjugate gradient; check numerical convergence.
 function fit(W,main,pair,enabled,replicates=3){
  let ps=terms.map((_,j)=>j<=K?main:enabled&& !enabled[j-K-1]?prior(0):pair),v=sd*sd/replicates;
  function coeff(z){let t=Array.from({length:N},zp);for(let i=0;i<N;i++)for(let j of lists[i])for(let k=0;k<d;k++)t[j][k]+=z[i*d+k];return t.map((a,j)=>applyV(a,ps[j]))}
  function op(z){let t=coeff(z),out=z.map(x=>v*x);for(let i=0;i<N;i++)for(let j of lists[i])for(let k=0;k<d;k++)out[i*d+k]+=t[j][k];return out}
  let b=W.flat(),x=b.map(()=>0),rr=b.slice(),p=rr.slice(),sq=dot(rr,rr),start=sq;
  let iter=0;for(;iter<350&&sq>1e-16*Math.max(start,1);iter++){let z=op(p),a=sq/dot(p,z);for(let j=0;j<x.length;j++){x[j]+=a*p[j];rr[j]-=a*z[j]}let n=dot(rr,rr),c=n/sq;for(let j=0;j<p.length;j++)p[j]=rr[j]+c*p[j];sq=n}
  if(sq>1e-12*Math.max(start,1))throw Error("CG failed "+sq/start);
  return {B:coeff(x),iterations:iter};
 }
 function confirmation(U,F){let rank=U?U.length:d,t=Math.log(pairs.length/.05),cut=rank+2*Math.sqrt(rank*t)+2*t;return F.map(z=>{let a=U?U.map(u=>dot(u,z)):z;return dot(a,a)/(4*sd*sd)>cut})}
 function countCalls(c,active){return {tp:c.filter((v,i)=>v&&active[i]).length,fp:c.filter((v,i)=>v&&!active[i]).length,n:c.filter(Boolean).length}}
 for(let seed=lo;seed<=hi;seed++){
  let g=rng(seed),gauss=()=>normal(g),vec=()=>Array.from({length:d},gauss),truth=[];
  for(let i=0;i<6;i++)truth.push(unit(orth(vec(),truth)));
  let Uold=truth.slice(0,4),Unew=[truth[0],truth[1],truth[4],truth[5]];
  let singles=Array.from({length:48},()=>combine(Uold,Array.from({length:r},gauss)).map(v=>v+.25*gauss()));
  let old=eig(cov(singles)).slice(0,r).map(z=>z.u);
  let base=Array.from({length:K+1},()=>combine(Uold,Array.from({length:r},()=>.5*gauss())));
  let active=Array(pairs.length).fill(false),perm=Array.from({length:pairs.length},(_,i)=>i);for(let i=0;i<5;i++){let j=i+Math.floor(g()*(perm.length-i));[perm[i],perm[j]]=[perm[j],perm[i]];active[perm[i]]=true}
  let pc=Array.from({length:pairs.length},()=>Array.from({length:r},()=>1.2*gauss()));
  let noise=Array.from({length:3},()=>terms.map(()=>vec().map(v=>sd*v)));
  let priv=unit(orth(vec(),Unew)).map(v=>2*v),X=Array.from({length:128},vec),eps=Array.from({length:128},gauss),cache={};
  for(let scenario of ["additive","stable","revised","private"]){
   let key=scenario==="private"?"revised":scenario,U=key==="stable"?Uold:Unew,act=key==="additive"?active.map(()=>false):active;
   if(!cache[key]){
    let B=[...base,...pc.map((a,i)=>act[i]?combine(U,a):zp())];
    let W=noise.map(n=>terms.map((m,i)=>predict(B,m).map((v,j)=>v+n[i][j])));
    let [D,C,F]=W.map(contrast),Wbar=terms.map((_,i)=>Array.from({length:d},(_,j)=>(W[0][i][j]+W[1][i][j]+W[2][i][j])/3));
    let E=eig(cov(D)),rev=E.slice(0,r).map(v=>v.u);
    let O=D.map(z=>project(z,old)),P=D.map((z,i)=>z.map((v,j)=>v-O[i][j])),eo=eig(cov(O)).slice(0,r).map(v=>v.u),ep=eig(cov(P)).slice(0,r).map(v=>v.u);
    let po=Array.from({length:r+1},(_,k)=>[...eo.slice(0,k),...ep.slice(0,r-k)]).concat([rev]);
    let M=cov(D),oldP=mat(d);for(let u of old)for(let i=0;i<d;i++)for(let j=0;j<d;j++)oldP[i][j]+=u[i]*u[j];
    let so=[0,.25,.5,1,2,4].map(t=>eig(M.map((a,i)=>a.map((v,j)=>v+t*oldP[i][j]))).slice(0,r).map(v=>v.u)).concat([old]);
    let loss=bank=>D.reduce((s,z,i)=>s+risk(project(z,bank).map(v=>.65*v),C[i]),0);
    let choose=opts=>opts.map(loss).reduce((k,v,i,a)=>v<a[k]?i:k,0);
    let pk=choose(po),sk=choose(so),part=po[pk],shr=so[sk];
    let cf=confirmation(old,F),cp=confirmation(part,F),cu=confirmation(null,F);
    let main=prior(.01,old,Array(r).fill(.5));
    // Factorial comparison: proposal evidence and endpoint validation are separable.
    function options(Z){
     let M=cov(Z),E=eig(M),O=Z.map(z=>project(z,old)),P=Z.map((z,i)=>z.map((v,j)=>v-O[i][j]));
     let a=eig(cov(O)).slice(0,r).map(v=>v.u),b=eig(cov(P)).slice(0,r).map(v=>v.u);
     return Array.from({length:r+1},(_,k)=>[...a.slice(0,k),...b.slice(0,r-k)]).concat([E.slice(0,r).map(v=>v.u)])
    }
    let jointD=fit(W[0],main,prior(.08),undefined,1).B.slice(K+1),jo=options(jointD);
    let jraw=choose(jo);
    let soft=U=>prior(.02,U,Array(r).fill(.38));
    let validation=(U,make)=>{let f=fit(W[0],main,make(U),undefined,1);return terms.reduce((s,m,i)=>s+risk(predict(f.B,m),W[1][i]),0)};
    function endpoint(opts,make){let losses=opts.map(u=>validation(u,make));return {i:losses.indexOf(Math.min(...losses)),losses}}
    let rawEnd=endpoint(po,bank),jointEnd=endpoint(jo,bank),jointSoft=endpoint(jo,soft),shrinkSoft=endpoint(so,soft);
    let JM=cov(jointD);
    let jso=[0,.25,.5,1,2,4].map(t=>eig(JM.map((a,i)=>a.map((v,j)=>v+t*oldP[i][j]))).slice(0,r).map(v=>v.u)).concat([old]);
    let jsHard=endpoint(jso,bank),jsSoft=endpoint(jso,soft);
    let conditionalCalls=countCalls(confirmation(jo[jointEnd.i],F),act);
    let choiceExtra={sameShrinkHard:jsHard.i,sameShrinkSoft:jsSoft.i,jointRaw:jraw,rawEnd:rawEnd.i,jointEnd:jointEnd.i,jointSoft:jointSoft.i,shrinkSoft:shrinkSoft.i};
    let lossesExtra={rawEnd:rawEnd.losses,jointEnd:jointEnd.losses,jointSoft:jointSoft.losses,shrinkSoft:shrinkSoft.losses};
    let specs={same_shrink_hard:[bank(jso[jsHard.i])],same_shrink_soft:[soft(jso[jsSoft.i])],joint_contrast:[bank(jo[jraw])],raw_endpoint:[bank(po[rawEnd.i])],joint_endpoint:[bank(jo[jointEnd.i])],joint_soft:[soft(jo[jointSoft.i])],frozen_soft:[soft(old)],shrink_soft:[soft(so[shrinkSoft.i])],additive:[prior(0)],frozen:[bank(old)],pca:[bank(rev)],partial:[bank(part)],shrink_pca:[bank(shr)],joint_iso:[prior(.08)],joint_cov:[prior(.02,E.map(v=>v.u),E.map(v=>Math.max(.02,v.value-4*sd*sd)))],partial_cert:[bank(part),cp],oracle:[bank(U),act]};
    let fits=Object.fromEntries(Object.entries(specs).map(([name,[p,en]])=>[name,fit(Wbar,main,p,en)]));
    let pairRisk=Object.fromEntries(Object.entries(fits).map(([name,f])=>[name,{all:pairs.reduce((s,_,i)=>s+risk(f.B[K+1+i],B[K+1+i]),0)/pairs.length,active:act.some(Boolean)?pairs.reduce((s,_,i)=>s+(act[i]?risk(f.B[K+1+i],B[K+1+i]):0),0)/act.filter(Boolean).length:null,null:pairs.reduce((s,_,i)=>s+(!act[i]?risk(f.B[K+1+i],B[K+1+i]):0),0)/act.filter(v=>!v).length}]));
    cache[key]={B,fits,pk,sk,choiceExtra,lossesExtra,conditionalCalls,calls:{frozen:countCalls(cf,act),partial:countCalls(cp,act),full:countCalls(cu,act)},pairRisk};
   }
   let c=cache[key],trueVec=m=>predict(c.B,m).map((v,i)=>v+(scenario==="private"&&(m&target)===target?priv[i]:0));
   let zshot=Object.fromEntries(Object.entries(c.fits).map(([name,f])=>[name,held.reduce((s,m)=>s+risk(predict(f.B,m),trueVec(m)),0)/held.length]));
   zshot.target_only=held.reduce((s,m)=>s+dot(trueVec(m),trueVec(m)),0)/held.length;
   let beta=trueVec(target),y=X.map((x,i)=>dot(x,beta)+eps[i]),means=Object.fromEntries(Object.entries(c.fits).map(([name,f])=>[name,predict(f.B,target)]));means.target_only=zp();
   let G=mat(d),h=zp(),k=0,curve={};
   for(let n of ns){for(;k<n;k++){let x=X[k];for(let i=0;i<d;i++){h[i]+=x[i]*y[k];for(let j=0;j<d;j++)G[i][j]+=x[i]*x[j]}}
    let A=G.map((a,i)=>a.map((v,j)=>v+(i===j?5:0)));
    curve[n]=Object.fromEntries(Object.entries(means).map(([name,m])=>[name,risk(solve(A,h.map((v,i)=>v+5*m[i])),beta)]))
   }
   rows.push({seed,scenario,partialChoice:c.pk,shrinkChoice:c.sk,calls:{...c.calls,conditional:c.conditionalCalls},choiceExtra:c.choiceExtra,lossesExtra:c.lossesExtra,pairRisk:c.pairRisk,zshot,curve,iterations:Object.fromEntries(Object.entries(c.fits).map(([k,f])=>[k,f.iterations]))});
  }
 }
 return {config:{lo,hi,d,r,K,sd,ns,held,terms,target},rows};
}
console.log(JSON.stringify(experiment(Number(process.argv[2]||26501),Number(process.argv[3]||26508)),null,2));
