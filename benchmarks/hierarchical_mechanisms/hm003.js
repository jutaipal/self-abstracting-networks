'use strict';
function hm003(lo=53001,hi=53004,n=600){
const D=24,C=12,K=4,H=3,L=D*D*C,sd=2;
function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
function normal(r){return Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r())}
function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function lab(n,k,r){return Array.from({length:n/k},()=>shuffle(Array.from({length:k},(_,i)=>i),r)).flat()}
function sample(n,shape,truth,r){let size=truth.length,c=new Float64Array(size),s=c.slice(),ss=c.slice();let probs=shape.map(d=>{let p=Array.from({length:d},(_,i)=>(i+1)**(-1.05)),z=p.reduce((a,b)=>a+b),a=0;return p.map(x=>a+=x/z)});
for(let q=0;q<n;q++){let i=0;for(let j=0;j<shape.length;j++){let u=r();i=i*shape[j]+probs[j].findIndex(v=>v>=u)}let y=truth[i]+sd*normal(r);c[i]++;s[i]+=y;ss[i]+=y*y}return{c,s,ss,n,shape}}
function coords(shape,h){let a=[];for(let j=shape.length-1;j>=0;j--){a.unshift(h%shape[j]);h=Math.floor(h/shape[j])}return a}
function loss(d,p){return d.ss.reduce((s,v,i)=>s+v-2*p[i]*d.s[i]+d.c[i]*p[i]**2,0)/d.n}
function block(d,groups,ks,lam=1){let n=ks.reduce((a,b)=>a*b),c=new Float64Array(n),s=c.slice(),map=new Int32Array(d.c.length);
for(let i=0;i<map.length;i++){let q=coords(d.shape,i),g=0;for(let j=0;j<ks.length;j++)g=g*ks[j]+groups[j][q[j]];map[i]=g;c[g]+=d.c[i];s[g]+=d.s[i]}
let m=s.map((x,i)=>x/(c[i]+lam));return {m,p:Float64Array.from(map,g=>m[g])}}
function optimise(d,groups,ks,axes,steps=12){
groups=groups.map(a=>a.slice());let q=block(d,groups,ks),cs=Array.from({length:d.c.length},(_,h)=>coords(d.shape,h));let obs=Array.from({length:d.c.length},(_,i)=>i).filter(i=>d.c[i]);let by=d.shape.map((n,j)=>Array.from({length:n},(_,i)=>obs.filter(h=>cs[h][j]===i)));
for(let t=0;t<steps;t++){let moved=0;for(let ax of axes){for(let i=0;i<d.shape[ax];i++){let old=groups[ax][i],best=Infinity,win=old;for(let k=0;k<ks[ax];k++){let e=0;for(let h of by[ax][i]){let z=0;for(let j=0;j<ks.length;j++)z=z*ks[j]+(j===ax?k:groups[j][cs[h][j]]);let mu=q.m[z];e+=d.c[h]*mu*mu-2*mu*d.s[h]}if(e<best-1e-10){best=e;win=k}}groups[ax][i]=win;moved+=+(win!==old)}q=block(d,groups,ks)}if(!moved)break}
return {groups,ks,p:q.p}}
function randgroups(shape,ks,r){return shape.map((d,j)=>Array.from({length:d},()=>Math.floor(r()*ks[j])))}
function choose(v,candidates){return candidates.reduce((a,b)=>loss(v,b.p)<loss(v,a.p)?b:a)}
function sourcefit(a,av,r){let c=[];for(let k of [3,4,6])for(let j=0;j<10;j++)c.push(optimise(a,randgroups(a.shape,[k,k],r),[k,k],[0,1]));return choose(av,c)}
function shrink(d,p,lam){return d.s.map((s,i)=>(s+lam*p[i])/(d.c[i]+lam))}
function error(truth,p,count,ex){let z={all:[0,0],unseen:[0,0],low:[0,0],seen:[0,0],exceptions:[0,0],shared:[0,0],zero:[0,0]},iid=0,w=0;for(let i=0;i<L;i++){let e=(truth[i]-p[i])**2,a=coords([D,D,C],i),wt=a.reduce((v,j)=>v*(j+1)**(-1.05),1);iid+=wt*e;w+=wt;let keys=["all",count[i]===0?"unseen":count[i]<=4?"low":"seen",ex[i]?"exceptions":"shared"];if(truth[i]===0)keys.push("zero");for(let k of keys){z[k][0]+=e;z[k][1]++}}return {iid:iid/w,...Object.fromEntries(Object.entries(z).map(([k,v])=>[k,v[1]?v[0]/v[1]:null])),n_unseen:z.unseen[1],n_exceptions:z.exceptions[1]}}

// Matched-evidence simultaneous group learning. Source and target have independent
// block coefficients, but common A/B memberships. No known group labels.
function jointfit(A,T,groups,ks,weight,steps=12){
groups=groups.map(x=>x.slice());let sk=ks.slice(0,2),q=block(T,groups,ks),u=block(A,groups.slice(0,2),sk);
let tc=Array.from({length:T.c.length},(_,i)=>coords(T.shape,i)),ac=Array.from({length:A.c.length},(_,i)=>coords(A.shape,i));
let tobs=Array.from({length:T.c.length},(_,i)=>i).filter(i=>T.c[i]),aobs=Array.from({length:A.c.length},(_,i)=>i).filter(i=>A.c[i]);
let tb=T.shape.map((d,j)=>Array.from({length:d},(_,i)=>tobs.filter(h=>tc[h][j]===i)));
let ab=A.shape.map((d,j)=>Array.from({length:d},(_,i)=>aobs.filter(h=>ac[h][j]===i)));
function cost(d,cs,obs,m,kk,ax,i,g){let e=0;for(let h of obs[ax][i]){let z=0;for(let j=0;j<kk.length;j++)z=z*kk[j]+(j===ax?g:groups[j][cs[h][j]]);let mu=m[z];e+=d.c[h]*mu*mu-2*mu*d.s[h]}return e}
for(let step=0;step<steps;step++){let moved=0;
for(let ax=0;ax<3;ax++){for(let i=0;i<T.shape[ax];i++){let old=groups[ax][i],win=old,best=Infinity;for(let g=0;g<ks[ax];g++){let e=cost(T,tc,tb,q.m,ks,ax,i,g)+(ax<2?weight*cost(A,ac,ab,u.m,sk,ax,i,g):0);if(e<best-1e-10){best=e;win=g}}groups[ax][i]=win;moved+=+(old!==win)}
q=block(T,groups,ks);u=block(A,groups.slice(0,2),sk)}
if(!moved)break}
return {groups,ks,p:q.p}}
// Conditional membership edits: retain global parent, override one identity in
// one learned context family. The block means are refitted for every proposal.
// Rank candidates by exact training loss of a frozen-coefficient local change;
// choose from top 12 by independent validation, up to six changes.
function editfit(T,Tv,m,maxEdits=6){
let [ka,kb,kc]=m.ks,gs=m.groups.map(a=>a.slice()),aa=Array.from({length:D},(_,i)=>Array(kc).fill(gs[0][i])),bb=Array.from({length:D},(_,i)=>Array(kc).fill(gs[1][i]));
let cs=Array.from({length:T.c.length},(_,i)=>coords(T.shape,i)),obs=Array.from({length:T.c.length},(_,i)=>i).filter(i=>T.c[i]);
function map(h){let [i,j,z]=cs[h],g=gs[2][z];return (aa[i][g]*kb+bb[j][g])*kc+g}
function fit(){let c=new Float64Array(ka*kb*kc),s=c.slice();for(let h of obs){let g=map(h);c[g]+=T.c[h];s[g]+=T.s[h]}let mu=s.map((x,i)=>x/(c[i]+1));return {mu,p:Float64Array.from({length:cs.length},(_,h)=>mu[map(h)])}}
let q=fit(),v=loss(Tv,q.p),edits=[];
for(let step=0;step<maxEdits;step++){
let pool=[];for(let axis=0;axis<2;axis++){let ar=axis?bb:aa,k=axis?kb:ka;for(let i=0;i<D;i++)for(let c=0;c<kc;c++){let old=ar[i][c];for(let g=0;g<k;g++){if(g===old)continue;let improvement=0,count=0;ar[i][c]=g;for(let h of obs){if(cs[h][axis]!==i||gs[2][cs[h][2]]!==c)continue;let p=q.p[h],pp=q.mu[map(h)];improvement+=2*(pp-p)*T.s[h]+T.c[h]*(p*p-pp*pp);count+=T.c[h]}ar[i][c]=old;if(count>=3&&improvement>0)pool.push({axis,i,c,g,score:improvement,count})}}}
pool.sort((a,b)=>b.score-a.score);let best=null;for(let e of pool.slice(0,12)){let ar=e.axis?bb:aa,old=ar[e.i][e.c];ar[e.i][e.c]=e.g;let f=fit(),z=loss(Tv,f.p);ar[e.i][e.c]=old;if(z<v-.002&&(!best||z<best.v))best={e,f,v:z}}
if(!best)break;let {e,f}=best;(e.axis?bb:aa)[e.i][e.c]=e.g;q=f;v=best.v;edits.push({...e,v})}
return {p:q.p,edits}}

const rows=[];
for(let seed=lo;seed<=hi;seed++)for(let condition of ["hierarchy","exceptions","structured_exceptions","no_context_sharing","unrelated"]){
let r=rng(seed),a=lab(D,K,r),b=lab(D,K,r),c=lab(C,H,r),coeff=()=>r()<.3?0:(r()<.5?-1:1)*(2+3*r()),w0=Array.from({length:K*K},coeff),w1=Array.from({length:K*K*(condition==="no_context_sharing"?C:H)},coeff);
let s0=Float64Array.from({length:D*D},(_,i)=>w0[a[Math.floor(i/D)]*K+b[i%D]]);let k3=condition==="no_context_sharing"?C:H,cc=k3===C?Array.from({length:C},(_,i)=>i):c;
let truth=Float64Array.from({length:L},(_,h)=>{let [i,j,k]=coords([D,D,C],h);return w1[(a[i]*K+b[j])*k3+cc[k]]}),ex=new Uint8Array(L);
if(condition==="exceptions")for(let i=0;i<L;i++)if(r()<.06){truth[i]=truth[i]===0?(r()<.5?-4:4):-truth[i];ex[i]=1}
if(condition==="structured_exceptions"){
// Five local changes of membership, active only for one C family.
// The latent rule is learnable through many member triples; never reveal these labels.
let editsA=[[1,0],[9,1],[20,2]],editsB=[[3,1],[17,0]];
for(let i=0;i<L;i++){let [u,v,z]=coords([D,D,C],i),g=cc[z],ga=a[u],gb=b[v];
if(editsA.some(e=>e[0]===u&&e[1]===g))ga=(ga+1)%K;
if(editsB.some(e=>e[0]===v&&e[1]===g))gb=(gb+1)%K;
let t=w1[(ga*K+gb)*k3+g];if(t!==truth[i]){truth[i]=t;ex[i]=1}}
}
if(condition==="unrelated")truth=Float64Array.from(shuffle(Array.from(truth),r));
let A=sample(4000,[D,D],s0,r),Av=sample(1000,[D,D],s0,r),T=sample(n,[D,D,C],truth,r),Tv=sample(800,[D,D,C],truth,r);
let g=sourcefit(A,Av,r),k=g.ks[0],rawC=Array.from({length:C},(_,i)=>i);
let ab={p:block(T,[...g.groups,rawC],[k,k,C]).p};
let candidates=[];for(let h of [2,3,4,6])for(let t=0;t<12;t++)candidates.push(optimise(T,[...g.groups,randgroups([C],[h],r)[0]],[k,k,h],[2]));
let hier=choose(Tv,candidates),revised=optimise(T,hier.groups,hier.ks,[0,1,2],8);
let joint=[];for(let kk of [3,4,6])for(let hh of [3,6])for(let t=0;t<6;t++)joint.push(optimise(T,randgroups(T.shape,[kk,kk,hh],r),[kk,kk,hh],[0,1,2],10));
let flat=choose(Tv,joint),jointCandidates=[];
for(let weight of [.25,1,4]){
jointCandidates.push(jointfit(A,T,hier.groups,hier.ks,weight));
for(let kk of [3,4,6])for(let hh of [3,6])for(let t=0;t<3;t++)jointCandidates.push(jointfit(A,T,randgroups(T.shape,[kk,kk,hh],r),[kk,kk,hh],weight))}
let jointMatched=choose(Tv,jointCandidates),edited=editfit(T,Tv,hier),editedJoint=editfit(T,Tv,jointMatched);
let ridge=choose(Tv,[.1,1,4,16,64].map(l=>({p:T.s.map((s,i)=>s/(T.c[i]+l))})));
let pr=(q)=>choose(Tv,[q,...[1,4,16,64].map(l=>({p:shrink(T,q.p,l)}))]);
let oracle={p:block(T,[a,b,cc],[K,K,k3]).p};
let adapt=choose(Tv,[ridge,ab,hier,revised,flat,jointMatched,edited,editedJoint,pr(ab),pr(hier),pr(revised),pr(flat),pr(jointMatched),pr(edited),pr(editedJoint)]);
let models={zero:{p:new Float64Array(L)},unpooled:ridge,learned_AB_separate_C:ab,learned_AB_then_C:hier,learned_AB_then_C_private:pr(hier),joint_target_groups:flat,joint_matched_evidence:jointMatched,conditional_edits:edited,conditional_edits_joint:editedJoint,conditional_edits_private:pr(edited),revision:revised,adaptive:adapt,oracle_groups:oracle,oracle_private:pr(oracle)};
for(let [method,m] of Object.entries(models))rows.push({seed,n,condition,method,edits:m.edits||[],source_k:k,context_k:hier.ks[2],...error(truth,m.p,T.c,ex)});
}
let summary=[];for(let condition of [...new Set(rows.map(x=>x.condition))])for(let method of [...new Set(rows.map(x=>x.method))]){let rr=rows.filter(x=>x.condition===condition&&x.method===method),o={condition,method,n:rr.length};for(let k of ["iid","all","unseen","low","seen","exceptions","shared","zero","n_unseen","n_exceptions","source_k","context_k"]){let v=rr.map(x=>x[k]).filter(x=>x!==null);o[k]=v.length?v.reduce((a,b)=>a+b,0)/v.length:null}summary.push(o)}return {rows,summary}
}
if(typeof process!=="undefined")console.log(JSON.stringify(hm003(Number(process.argv[2]||53001),Number(process.argv[3]||53004),Number(process.argv[4]||600))));
