// IID correlated-proxy local traps: same two-feature budget per context; exact population counterexample.
function experiment(seeds=48){
const G=12,D=4,sigma=.12,prob=Array.from({length:G},(_,i)=>(i+1)**(-.8)),sum=prob.reduce((a,b)=>a+b,0);for(let g=0;g<G;g++)prob[g]/=sum;
const truth=Array.from({length:G},(_,i)=>1.7*(i+1)**(-.65));
function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
function inv(A){let n=A.length,M=A.map((v,i)=>[...v,...Array.from({length:n},(_,j)=>+(i===j))]);for(let j=0;j<n;j++){let q=M[j][j];if(q<1e-10)return null;for(let k=0;k<2*n;k++)M[j][k]/=q;for(let i=0;i<n;i++)if(i!==j){let z=M[i][j];for(let k=0;k<2*n;k++)M[i][k]-=z*M[j][k]}}return M.map(a=>a.slice(n))}
function data(n,r,keep=false){let stats=Array.from({length:G},()=>({A:Array.from({length:D},()=>Array(D).fill(0)),b:Array(D).fill(0),yy:0,n:0})),rows=[];for(let i=0;i<n;i++){let u=r(),g=0;while(g<G-1&&u>prob[g])u-=prob[g++];let a=normal(r),b=normal(r),z=normal(r),v=normal(r),dose=.5+r(),x=[a,b,a+b+.65*z,a+b-.65*z+.3*v].map(x=>x*dose),f=truth[g]*(x[0]+x[1]),y=f+sigma*normal(r),s=stats[g];s.n++;s.yy+=y*y;for(let j=0;j<D;j++){s.b[j]+=x[j]*y;for(let k=0;k<D;k++)s.A[j][k]+=x[j]*x[k]}if(keep)rows.push({g,x,y,f})}return {stats,rows}}
function fit(s,ix){let w=Array(D).fill(0);if(!ix.length)return w;let I=inv(ix.map(i=>ix.map(j=>s.A[i][j])));if(!I)return w;let b=ix.map(i=>s.b[i]);ix.forEach((i,j)=>w[i]=dot(I[j],b));return w}
function loss(s,w){return s.yy-2*dot(s.b,w)+w.reduce((a,v,i)=>a+v*dot(s.A[i],w),0)}
function pool(A,B){return A.map((s,g)=>({A:s.A.map((a,i)=>a.map((v,j)=>v+B[g].A[i][j])),b:s.b.map((v,i)=>v+B[g].b[i]),yy:s.yy+B[g].yy,n:s.n+B[g].n}))}
let pairs=[];for(let i=0;i<D;i++)for(let j=i+1;j<D;j++)pairs.push([i,j]);
function best(A,V,sets){return sets.map(ix=>({ix,l:loss(V,fit(A,ix))})).sort((a,b)=>a.l-b.l)[0].ix}
function climb(A,V){let first=best(A,A,Array.from({length:D},(_,i)=>[i]))[0],ix=best(A,A,pairs.filter(a=>a.includes(first)));for(let it=0;it<6;it++){let q=best(A,V,pairs.filter(a=>a.some(j=>ix.includes(j))));if(q.every(j=>ix.includes(j)))break;let improve=loss(V,fit(A,ix))-loss(V,fit(A,q));if(improve<=1e-10)break;ix=q}return ix}
function feature(A,B){let all=[0,1,2,3],ia=inv(A.A),ib=inv(B.A);if(!ia||!ib)return [];let wa=ia.map(v=>dot(v,A.b)),wb=ib.map(v=>dot(v,B.b));return all.filter(j=>Math.abs(wa[j])/(sigma*Math.sqrt(ia[j][j]))>3&&Math.sign(wa[j])*wb[j]/(sigma*Math.sqrt(ib[j][j]))>2).sort((i,j)=>Math.abs(wa[j])/Math.sqrt(ia[j][j])-Math.abs(wa[i])/Math.sqrt(ia[i][i])).slice(0,2)}
const base=[[1,0,0,0],[0,1,0,0],[1,1,.65,0],[1,1,-.65,.3]],cov=base.map(a=>base.map(b=>dot(a,b)));
const pop={A:cov,b:cov.map(a=>a[0]+a[1]),yy:2,n:1};
let population=pairs.map(ix=>({ix,mse:loss(pop,fit(pop,ix))}));
let rows=[];
for(let seed=0;seed<seeds;seed++)for(let n of [2048,8192]){
 let r=rng(39113+seed*229+n),A=data(n,r).stats,B=data(n,r).stats,C=pool(A,B),test=data(8192,r,true).rows;
 let models={greedy_swap:A.map((s,g)=>climb(s,B[g])),greedy_train:A.map(s=>climb(s,s)),global_pair:A.map((s,g)=>best(s,B[g],pairs)),feature:A.map((s,g)=>feature(s,B[g])),full:A.map(()=>[0,1,2,3])};
 for(let [method,ix] of Object.entries(models)){let W=C.map((s,g)=>fit(s,ix[g])),hit=ix.reduce((s,a)=>s+a.filter(j=>j<2).length,0),fp=ix.reduce((s,a)=>s+a.filter(j=>j>=2).length,0),exact=ix.filter(a=>a.length===2&&a.includes(0)&&a.includes(1)).length,proxy=ix.filter(a=>a.length===2&&a.includes(2)&&a.includes(3)).length,excess=0,empirical=0,noisy=0,noiseOnly=0;for(let g=0;g<G;g++){let e=[-truth[g],-truth[g],0,0];for(let j=0;j<D;j++)for(let k=0;k<D;k++)e[k]+=W[g][j]*base[j][k];excess+=prob[g]*(13/12)*dot(e,e)}for(let t of test){let p=dot(W[t.g],t.x);empirical+=(p-t.f)**2;noisy+=(p-t.y)**2;noiseOnly+=(t.f-t.y)**2}rows.push({seed,n,method,hit,fp,exact,proxy,excess,empirical:empirical/test.length,noisy:noisy/test.length,noiseOnly:noiseOnly/test.length})}
}
return {rows,population}
}
const {rows,population}=experiment(Number(process.argv[2]||48));const keys=Object.keys(rows[0]);console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));console.error(JSON.stringify(population));
