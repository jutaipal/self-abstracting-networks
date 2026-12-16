// Joint vs sequential shoulder feature estimation; Node.js, no dependencies.
function experiment(seeds=12){
const L=61,X=Float64Array.from({length:L},(_,i)=>(i-30)/6),sigma=.8;
function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const dot=(a,b)=>{let s=0;for(let i=0;i<L;i++)s+=a[i]*b[i];return s},sub=(a,b)=>a.map((v,i)=>v-b[i]),mean=a=>a.reduce((s,v)=>s+v,0)/L,cent=a=>{let m=mean(a);return a.map(v=>v-m)},g=(c,w)=>X.map(x=>Math.exp(-.5*((x-c)/w)**2));
const ts=[];for(let c=-4;c<=4.001;c+=.25)for(let w of [.35,.5,.75,1,1.3,1.6]){let h=g(c,w),v=cent(h);ts.push({c,w,h,v,nn:dot(v,v)})}
const H=ts.length,G=ts.map(t=>Float64Array.from(ts,u=>dot(t.v,u.v)));
function solve(A,b){let n=b.length,M=A.map((a,i)=>[...a,b[i]]);for(let j=0;j<n;j++){let v=M[j][j];if(v<1e-10)return null;for(let k=j;k<=n;k++)M[j][k]/=v;for(let i=0;i<n;i++)if(i!==j){let q=M[i][j];for(let k=j;k<=n;k++)M[i][k]-=q*M[j][k]}}return M.map(a=>a[n])}
function nn(A,b){let n=b.length,best=0,coef=Array(n).fill(0);for(let mask=1;mask<(1<<n);mask++){let ix=Array.from({length:n},(_,i)=>i).filter(i=>mask>>i&1),a=solve(ix.map(i=>ix.map(j=>A[i][j])),ix.map(i=>b[i]));if(!a||a.some(x=>x<0))continue;let score=a.reduce((s,v,j)=>s+v*b[ix[j]],0);if(score>best){best=score;coef=Array(n).fill(0);ix.forEach((v,j)=>coef[v]=a[j]);}}return {score:best,coef}}
function fit(y,atoms,frozen=null){let hs=atoms.map(a=>g(a.c,a.w)),vs=hs.map(cent),yc=cent(y),a;if(frozen){let r=yc.slice();for(let j=0;j<frozen.length;j++)r=r.map((v,i)=>v-frozen[j]*vs[j][i]);let h=vs[vs.length-1];a=[...frozen,Math.max(0,dot(h,r)/dot(h,h))]}else a=nn(vs.map(v=>vs.map(w=>dot(v,w))),vs.map(v=>dot(v,yc))).coef;let p=yc.map((_,i)=>a.reduce((s,v,j)=>s+v*vs[j][i],mean(y))),e=sub(y,p);return {atoms:atoms.map((t,i)=>({c:t.c,w:t.w,a:a[i]})),p,sse:dot(e,e)}}
function refine(y,m,frozen=false){let fixed=frozen?m.atoms.slice(0,-1).map(a=>a.a):null;for(let step of [.125,.0625,.03125])for(let sweep=0;sweep<2;sweep++)for(let j=frozen?m.atoms.length-1:0;j<m.atoms.length;j++)for(let k of ["c","w"]){let best=m;for(let d of [-step,step]){let a=m.atoms.map(t=>({...t}));a[j][k]+=d;if(a[j].w<.25||a[j].w>2.2||Math.abs(a[j].c)>4.5||a.some((t,i)=>i!==j&&Math.abs(t.c-a[j].c)<.15))continue;let q=fit(y,a,fixed);if(q.sse<best.sse)best=q}m=best}return m}
function bestSingle(y){let yc=cent(y),b=ts.map(t=>dot(t.v,yc)),i=b.reduce((best,v,i)=>Math.max(0,v)**2/ts[i].nn>Math.max(0,b[best])**2/ts[best].nn?i:best,0);return refine(y,fit(y,[ts[i]]))}
function asym(y,m){let t=m.atoms[0];function f(a){let h=X.map(x=>Math.exp(-.5*((x-a.c)/(x<a.c?a.wl:a.wr))**2)),v=cent(h),amp=Math.max(0,dot(v,cent(y))/dot(v,v)),p=v.map(z=>mean(y)+amp*z),e=sub(y,p);return {atom:{...a,a:amp},atoms:[{c:a.c,w:(a.wl+a.wr)/2,a:amp}],p,sse:dot(e,e)}}
let q=f({c:t.c,wl:t.w,wr:t.w});for(let step of [.125,.0625,.03125])for(let sweep=0;sweep<3;sweep++)for(let k of ["c","wl","wr"]){let best=q;for(let d of [-step,step]){let a={...q.atom};a[k]+=d;if(Math.min(a.wl,a.wr)<.25||Math.max(a.wl,a.wr)>2.2)continue;let z=f(a);if(z.sse<best.sse)best=z}q=best}return q}
function greedy(y,parent,frozen){let r=sub(y,parent.p),best=-Infinity,t0=null;for(let t of ts){if(parent.atoms.some(a=>Math.abs(a.c-t.c)<.35))continue;let v=dot(t.v,r)/Math.sqrt(t.nn);if(v>best){best=v;t0=t}}return refine(y,fit(y,[...parent.atoms,t0],frozen?parent.atoms.map(a=>a.a):null),frozen)}
function peaks(y){let out=new Set();for(let w of [.3,.5,.8,1.15]){let z=X.map((x,i)=>{let a=0,b=0,c=0;for(let j=0;j<L;j++){let d=(X[j]-x)/w,k=Math.exp(-.5*d*d);a+=k*y[j];b+=k;c+=k*(1-d*d)*y[j]}return c/b});for(let i=2;i<L-2;i++)if(z[i]>0&&z[i]>=z[i-1]&&z[i]>z[i+1]){for(let j=0;j<H;j++)if(Math.abs(ts[j].c-X[i])<.26)out.add(j)}}return [...out]}
function pairScore(i,j,b){let u=G[i][i],v=G[j][j],k=G[i][j],det=u*v-k*k;if(det<1e-9)return -Infinity;let a=(b[i]*v-b[j]*k)/det,c=(b[j]*u-b[i]*k)/det;return a>0&&c>0?a*b[i]+c*b[j]:-Infinity}
function joint(y,ids,parent,diverse=false){let yc=cent(y),b=ts.map(t=>dot(t.v,yc)),pairs=[],bins=new Map();for(let ii=0;ii<ids.length;ii++)for(let jj=ii+1;jj<ids.length;jj++){let i=ids[ii],j=ids[jj];if(Math.abs(ts[i].c-ts[j].c)<.35)continue;let score=pairScore(i,j,b);if(!Number.isFinite(score))continue;if(diverse){let key=[Math.round(ts[i].c/.5),Math.round(ts[j].c/.5)].sort((a,b)=>a-b).join(',');if(!bins.has(key)||score>bins.get(key).score)bins.set(key,{i,j,score})}else if(pairs.length<6||score>pairs[pairs.length-1].score){pairs.push({i,j,score});pairs.sort((a,b)=>b.score-a.score);if(pairs.length>6)pairs.pop()}}
if(diverse)pairs=[...bins.values()].sort((a,b)=>b.score-a.score).slice(0,20);let two=parent,three=parent;for(let p of pairs){let q=refine(y,fit(y,[ts[p.i],ts[p.j]]));if(q.sse<two.sse)two=q}
let triples=[],tbins=new Map();for(let p of pairs)for(let k of ids){if([p.i,p.j].some(j=>Math.abs(ts[j].c-ts[k].c)<.35))continue;let ix=[p.i,p.j,k],A=ix.map(i=>ix.map(j=>G[i][j])),a=solve(A,ix.map(i=>b[i]));if(!a||a.some(v=>v<=0))continue;let score=a.reduce((s,v,j)=>s+v*b[ix[j]],0);if(diverse){let key=ix.map(i=>Math.round(ts[i].c/.5)).sort((a,b)=>a-b).join(',');if(!tbins.has(key)||score>tbins.get(key).score)tbins.set(key,{ix,score})}else if(triples.length<4||score>triples[triples.length-1].score){triples.push({ix,score});triples.sort((a,b)=>b.score-a.score);if(triples.length>4)triples.pop()}}
if(diverse)triples=[...tbins.values()].sort((a,b)=>b.score-a.score).slice(0,10);for(let t of triples){let q=refine(y,fit(y,t.ix.map(i=>ts[i])));if(q.sse<three.sse)three=q}return [two,three]}
function tripleDirect(y,parent){
 let yc=cent(y),b=ts.map(t=>dot(t.v,yc)),ids=Array.from({length:H},(_,i)=>i).filter(i=>[.5,1.3].includes(ts[i].w)),bins=new Map();
 for(let ii=0;ii<ids.length;ii++)for(let jj=ii+1;jj<ids.length;jj++)for(let kk=jj+1;kk<ids.length;kk++){
 let i=ids[ii],j=ids[jj],k=ids[kk];if(Math.abs(ts[i].c-ts[j].c)<.5||Math.abs(ts[i].c-ts[k].c)<.5||Math.abs(ts[j].c-ts[k].c)<.5)continue;
 let a=G[i][i],d=G[j][j],f=G[k][k],c=G[i][j],e=G[i][k],h=G[j][k],A=d*f-h*h,B=e*h-c*f,C=c*h-d*e,D=a*f-e*e,E=c*e-a*h,F=a*d-c*c,det=a*A+c*B+e*C;if(det<1e-8)continue;
 let u=(A*b[i]+B*b[j]+C*b[k])/det,v=(B*b[i]+D*b[j]+E*b[k])/det,w=(C*b[i]+E*b[j]+F*b[k])/det;if(Math.min(u,v,w)<=0)continue;
 let score=u*b[i]+v*b[j]+w*b[k],ix=[i,j,k],key=ix.map(i=>Math.round(ts[i].c/.5)).sort((a,b)=>a-b).join(',');if(!bins.has(key)||bins.get(key).score<score)bins.set(key,{ix,score});
 }
 let q=parent;for(let t of [...bins.values()].sort((a,b)=>b.score-a.score).slice(0,12)){let m=refine(y,fit(y,t.ix.map(i=>ts[i])));if(m.sse<q.sse)q=m}return q;
}
function sparse(y,v,n){let yc=cent(y),r=yc.slice(),a=new Float64Array(H),best=null,bs=Infinity,mu=mean(y);
 for(let lam of [8,4,2,1,.5,0]){let l=lam*sigma/Math.sqrt(n);
 for(let it=0;it<32;it++){let max=0;for(let j=0;j<H;j++){let t=ts[j],z=Math.max(0,a[j]+(dot(t.v,r)-l*Math.sqrt(t.nn))/t.nn),d=z-a[j];if(Math.abs(d)<1e-10)continue;a[j]=z;max=Math.max(max,Math.abs(d));for(let i=0;i<L;i++)r[i]-=d*t.v[i];}if(max<1e-5)break}
 let p=y.map((z,i)=>z-r[i]),e=sub(v,p),score=dot(e,e);if(score<bs){bs=score;best={p,atoms:ts.map((t,j)=>({c:t.c,w:t.w,a:a[j]})).filter(t=>t.a>1e-6)}}
 }return best}
function accept(v,p,q,n,z=2.326){let d=sub(q.p,p.p),a=sub(v,p.p),b=sub(v,q.p),gain=dot(a,a)-dot(b,b),se=2*sigma/Math.sqrt(n)*Math.sqrt(dot(d,d));return se>0&&gain>z*se}
function choose(v,base,alts,n){let m=base;for(let q of alts)if(q.atoms.length>m.atoms.length&&q.atoms.every(t=>t.a>.005)&&accept(v,m,q,n))m=q;return m}
function match(atoms,truth){let best=0;function rec(i,used,n){if(i===truth.length){best=Math.max(best,n);return}rec(i+1,used,n);for(let j=0;j<atoms.length;j++)if(!used.includes(j)&&Math.abs(atoms[j].c-truth[i].c)<.4&&Math.abs(Math.log(atoms[j].w/truth[i].w))<.55){rec(i+1,[...used,j],n+1)}}rec(0,[],0);return best}
let rows=[];
for(let seed=0;seed<seeds;seed++)for(let task of ["null","asym","weak","triple"]){
let r=rng(4137+(seed+36)*137),c=(r()-.5)*.4,w=1.15+(r()-.5)*.24,sgn=r()<.5?-1:1,truth=[{c,w,a:1}];
if(!["null","asym"].includes(task))truth.push({c:c+sgn*1.15,w:.48+(r()-.5)*.12,a:task==="weak"?.12:.28});if(task==="triple")truth.push({c:c-sgn*1.05,w:.42+(r()-.5)*.1,a:.17});
let y0=X.map(x=>.1+truth.reduce((s,t)=>s+t.a*Math.exp(-.5*((x-t.c)/(task==="asym"?t.w*(x<t.c?.82:1.18):t.w))**2),0)),np=0;for(let i=1;i<L-1;i++)np+=+(y0[i]>y0[i-1]&&y0[i]>=y0[i+1]);
let a=new Float64Array(L),b=new Float64Array(L);
for(let n=1;n<=4096;n++){for(let i=0;i<L;i++){a[i]+=y0[i]+sigma*normal(r);b[i]+=y0[i]+sigma*normal(r)}if(![1024,4096].includes(n))continue;let y=a.map(v=>v/n),v=b.map(v=>v/n),p=bestSingle(y),as=asym(y,p),base=accept(v,p,as,n)?as:p;
let r2=greedy(y,p,false),r3=greedy(y,r2,false),ids=peaks(y),all=Array.from({length:H},(_,i)=>i),div=joint(y,all,p,true),direct=tripleDirect(y,p),sl=sparse(y,v,n);
for(let [method,alts] of Object.entries({refit:[r2,r3],diverse_grid:div,direct_triple:[div[0],direct],nn_lasso:[sl]})){let m=method==='nn_lasso'?sl:choose(v,base,alts,n),e=sub(m.p,y0),hit=match(m.atoms,truth);rows.push({seed:seed+36,task,n,method,mse:dot(e,e)/L,features:m.atoms.length,matched:hit,full_recovery:+(hit===truth.length&&m.atoms.length===truth.length),false_features:m.atoms.length-hit,peaks:np,pool:ids.length});}
}}
return rows}
const rows=experiment(Number(process.argv[2]||12));const keys=Object.keys(rows[0]);console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
