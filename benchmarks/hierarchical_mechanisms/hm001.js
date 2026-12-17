'use strict';
function hm001(lo=51001,hi=51008){
 const D=24,K=4,L=D*D,sd=2;const zeros=()=>new Float64Array(L);
 function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
 function normal(r){return Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r())}
 function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 function labels(r){return Array.from({length:D/K},()=>shuffle([0,1,2,3],r)).flat()}
 function sample(n,truth,r){let c=zeros(),s=zeros(),ss=zeros();let p=Array.from({length:D},(_,i)=>(i+1)**(-1.05)),sum=p.reduce((a,b)=>a+b);let acc=0;p=p.map(x=>acc+=x/sum);function pick(){let a=r();return p.findIndex(v=>v>=a)}
 for(let q=0;q<n;q++){let i=pick()*D+pick(),y=truth[i]+sd*normal(r);c[i]++;s[i]+=y;ss[i]+=y*y}return {c,s,ss,n}}
 function merge(a,b){return {c:a.c.map((v,i)=>v+b.c[i]),s:a.s.map((v,i)=>v+b.s[i]),ss:a.ss.map((v,i)=>v+b.ss[i]),n:a.n+b.n}}
 function loss(data,p){let s=0;for(let i=0;i<L;i++)s+=data.ss[i]-2*p[i]*data.s[i]+data.c[i]*p[i]*p[i];return s/data.n}
 function block(data,a,b,k,lam=1){let c=new Float64Array(k*k),s=new Float64Array(k*k);for(let i=0;i<D;i++)for(let j=0;j<D;j++){let g=a[i]*k+b[j],h=i*D+j;c[g]+=data.c[h];s[g]+=data.s[h]}let m=s.map((v,i)=>v/(c[i]+lam));return {m,c,p:Float64Array.from({length:L},(_,h)=>m[a[Math.floor(h/D)]*k+b[h%D]])}}
 function fitgroups(data,k,init=null,steps=15){let a=init?init.a.slice():null,b=init?init.b.slice():null;let q=block(data,a,b,k);
 for(let it=0;it<steps;it++){let moved=0;
 for(let axis=0;axis<2;axis++){for(let i=0;i<D;i++){let best=Infinity,g0=(axis?b:a)[i],g1=g0;
 for(let g=0;g<k;g++){let s=0;for(let j=0;j<D;j++){let h=axis?j*D+i:i*D+j,mu=q.m[axis?a[j]*k+g:g*k+b[j]];s+=data.c[h]*mu*mu-2*mu*data.s[h]}if(s<best-1e-10){best=s;g1=g}}
 if(g1!==g0){(axis?b:a)[i]=g1;moved++}}q=block(data,a,b,k)}
 if(!moved)break}
 return {a,b,k,p:q.p}}
 function learn(data,valid,seed){let rr=rng(seed),best=null;for(let k of [2,3,4,6]){for(let it=0;it<12;it++){let init={a:Array.from({length:D},()=>Math.floor(rr()*k)),b:Array.from({length:D},()=>Math.floor(rr()*k))};let m=fitgroups(data,k,init);let v=loss(valid,m.p);if(!best||v<best.v)best={...m,v}}}return best}
 function lowrank(data,rank,lam,seed){
 let rr=rng(seed);let U=Array.from({length:D},()=>Float64Array.from({length:rank},()=>.2*normal(rr))),V=Array.from({length:D},()=>Float64Array.from({length:rank},()=>.2*normal(rr)));
 // coordinate ridge minimisation of weighted factorisation objective
 for(let it=0;it<35;it++)for(let axis=0;axis<2;axis++){let A=axis?V:U,B=axis?U:V;for(let i=0;i<D;i++)for(let k=0;k<rank;k++){let num=0,den=lam;for(let j=0;j<D;j++){let h=axis?j*D+i:i*D+j,n=data.c[h];if(!n)continue;let other=0;for(let l=0;l<rank;l++)if(l!==k)other+=A[i][l]*B[j][l];num+=B[j][k]*(data.s[h]-n*other);den+=n*B[j][k]**2}A[i][k]=num/den}}
 return Float64Array.from({length:L},(_,h)=>U[Math.floor(h/D)].reduce((s,u,k)=>s+u*V[h%D][k],0))}
 function jointlowrank(src,tgt,rank,lam,seed){
 // Common A embeddings, task-specific B embeddings: continuous transfer control.
 let rr=rng(seed);let U=Array.from({length:D},()=>Float64Array.from({length:rank},()=>.2*normal(rr))),V=Array.from({length:2*D},()=>Float64Array.from({length:rank},()=>.2*normal(rr))),dat=[src,tgt];
 for(let it=0;it<40;it++)for(let axis=0;axis<2;axis++){let A=axis?V:U,B=axis?U:V;for(let i=0;i<A.length;i++)for(let k=0;k<rank;k++){let num=0,den=lam;for(let j=0;j<B.length;j++){let t=axis?Math.floor(i/D):Math.floor(j/D),h=axis?j*D+i%D:i*D+j%D,n=dat[t].c[h];if(!n)continue;let other=0;for(let l=0;l<rank;l++)if(l!==k)other+=A[i][l]*B[j][l];num+=B[j][k]*(dat[t].s[h]-n*other);den+=n*B[j][k]**2}A[i][k]=num/den}}
 return Float64Array.from({length:L},(_,h)=>U[Math.floor(h/D)].reduce((s,u,k)=>s+u*V[D+h%D][k],0))}
 function select(valid,ps){return ps.reduce((a,p)=>loss(valid,p)<loss(valid,a)?p:a)}
 function errors(truth,p,counts,base,exception){
 let groups={all:[0,0],unseen:[0,0],low:[0,0],high:[0,0],exceptions:[0,0],shared:[0,0],zero:[0,0]},iid=0,wt=0;
 for(let i=0;i<L;i++){let e=(p[i]-truth[i])**2,keys=["all",counts[i]===0?"unseen":counts[i]<=4?"low":"high",exception[i]?"exceptions":"shared"];if(truth[i]===0)keys.push("zero");for(let k of keys){groups[k][0]+=e;groups[k][1]++}let w=((Math.floor(i/D)+1)*(i%D+1))**(-1.05);iid+=w*e;wt+=w}
 return {iid:iid/wt,...Object.fromEntries(Object.entries(groups).map(([k,v])=>[k,v[1]?v[0]/v[1]:null])),n_unseen:groups.unseen[1],n_low:groups.low[1],n_exceptions:groups.exceptions[1]}}
 const rows=[];
 for(let seed=lo;seed<=hi;seed++)for(let condition of ["shared","exceptions","unrelated","changed"]){
 let rr=rng(seed),a=labels(rr),b=labels(rr),aa=a.slice(),bb=b.slice();
 if(condition==="changed"){aa=labels(rr);bb=labels(rr)}
 let coef=()=>Float64Array.from({length:K*K},()=>rr()<.35?0:(rr()<.5?-1:1)*(2+3*rr()));
 let w0=coef(),w1=coef(),source=Float64Array.from({length:L},(_,h)=>w0[a[Math.floor(h/D)]*K+b[h%D]]),base=Float64Array.from({length:L},(_,h)=>w1[aa[Math.floor(h/D)]*K+bb[h%D]]),target=base.slice(),exc=new Uint8Array(L);
 if(condition==="exceptions"){for(let i=0;i<L;i++)if(rr()<.12){target[i]=base[i]===0?(rr()<.5?-4:4):-base[i];exc[i]=1}}
 if(condition==="unrelated"){let tmp=shuffle(Array.from(target),rr);target=Float64Array.from(tmp)}
 let A=sample(4000,source,rr),Av=sample(1000,source,rr),T=sample(600,target,rr),Tv=sample(300,target,rr);
 let g=learn(A,Av,seed+10),ind=learn(T,Tv,seed+20),fixed=block(T,g.a,g.b,g.k).p,indp=ind.p,rev=fitgroups(T,g.k,g,10);
 let gp=block(T,aa,bb,K).p;
 let ridge=select(Tv,[.1,1,4,16,64].map(l=>T.s.map((s,i)=>s/(T.c[i]+l))));
 let lrs=[],jlrs=[];for(let k of [2,4,6])for(let l of [1,4,12]){lrs.push(lowrank(T,k,l,seed+3));jlrs.push(jointlowrank(A,T,k,l,seed+3))}
 let privatep=(p,l)=>T.s.map((s,i)=>(s+l*p[i])/(T.c[i]+l));
 let adapt=select(Tv,[fixed,rev.p,indp,ridge,...[1,4,16,64].flatMap(l=>[privatep(fixed,l),privatep(rev.p,l),privatep(indp,l)])]);
 let preds={zero:zeros(),unpooled_ridge:ridge,lowrank:select(Tv,lrs),joint_lowrank:select(Tv,jlrs),independent_groups:indp,source_groups:fixed,source_revised:rev.p,source_private:select(Tv,[fixed,...[1,4,16,64].map(l=>privatep(fixed,l))]),adaptive:adapt,oracle_groups:gp,oracle_groups_private:select(Tv,[gp,...[1,4,16,64].map(l=>privatep(gp,l))])};
 for(let [method,p] of Object.entries(preds))rows.push({seed,condition,method,k:g.k,...errors(target,p,T.c,base,exc)});
 }
 const summary=[];for(let condition of ["shared","exceptions","unrelated","changed"])for(let method of [...new Set(rows.map(x=>x.method))]){let a=rows.filter(x=>x.condition===condition&&x.method===method);let row={condition,method,n:a.length};for(let k of ["iid","all","unseen","low","high","exceptions","shared","zero","n_unseen","n_low","n_exceptions","k"]){let v=a.map(x=>x[k]).filter(x=>x!==null);row[k]=v.length?v.reduce((x,y)=>x+y,0)/v.length:null}summary.push(row)}return {rows,summary};
}
if(typeof process!=="undefined")console.log(JSON.stringify(hm001(Number(process.argv[2]||51001),Number(process.argv[3]||51008))));
