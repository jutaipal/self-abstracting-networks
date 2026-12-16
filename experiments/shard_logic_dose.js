// Unknown Boolean gate and dose-response family from context-specific coefficient observations.
function experiment(seeds=64){
const T=32,sigma=1.5,D=[.25,.75,1.5],gates={OR:[0,1,1,1],AND:[0,0,0,1],XOR:[0,1,1,0],A:[0,1,0,1],B:[0,0,1,1],always:[1,1,1,1]},names=Object.keys(gates);
function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const dose=(d,f)=>f==="linear"?d:d/(.5+d);
const patterns=names.flatMap(g=>["linear","saturating"].map(f=>({g,f,h:Array.from({length:12},(_,i)=>gates[g][Math.floor(i/3)]*dose(D[i%3],f))})));
function solve(A,b){let n=b.length,M=A.map((a,i)=>[...a,b[i]]);for(let j=0;j<n;j++){let v=M[j][j];if(Math.abs(v)<1e-12)return null;for(let k=j;k<=n;k++)M[j][k]/=v;for(let i=0;i<n;i++)if(i!==j){let q=M[i][j];for(let k=j;k<=n;k++)M[i][k]-=q*M[j][k]}}return M.map(a=>a[n])}
function fit(y,w,hs){let b=hs.map(h=>h.reduce((s,v,i)=>s+w[i]*v*y[i],0)),A=hs.map(h=>hs.map(k=>h.reduce((s,v,i)=>s+w[i]*v*k[i],0)));for(let i=0;i<A.length;i++)A[i][i]+=1e-9;let a=solve(A,b);return y.map((_,i)=>a.reduce((s,v,j)=>s+v*hs[j][i],0))}
function loss(a,b,w){return a.reduce((s,v,i)=>s+w[i]*(v-b[i])**2,0)}
const linearHs=Array.from({length:3},(_,j)=>Array.from({length:12},(_,i)=>{let s=Math.floor(i/3),d=D[i%3];return d*(j===0?1:j===1?+(s&1):+(s>>1))}));
const lookup=Array.from({length:12},(_,j)=>Array.from({length:12},(_,i)=>+(i===j)));
let rows=[];
for(let seed=0;seed<seeds;seed++)for(let regime of ["balanced","rare_overlap","missing_overlap"]){
let r=rng(9711+seed*227);
for(let j=0;j<T;j++){
let gate=j<12?"OR":names[(j-12)%names.length],f=j%2?"linear":"saturating",beta=2.4*(j+1)**(-.65)*(r()<.5?-1:1),t=patterns.find(p=>p.g===gate&&p.f===f).h.map(v=>beta*v);
for(let n of [64,256,1024]){
let counts=Array.from({length:12},(_,i)=>{let s=Math.floor(i/3);return regime==="balanced"?n:s===0?n*4:s===3?(regime==="missing_overlap"?0:Math.max(1,Math.round(n/32))):n;});
let y=t.map((v,i)=>counts[i]?v+sigma/Math.sqrt(counts[i])*normal(r):0),v=t.map((x,i)=>counts[i]?x+sigma/Math.sqrt(counts[i])*normal(r):0);
let candidates=patterns.map(p=>({...p,pred:fit(y,counts,[p.h])})).map(p=>({...p,loss:loss(p.pred,v,counts)})).sort((a,b)=>a.loss-b.loss);
let best=candidates[0],alt=candidates.find(p=>p.g!==best.g),d=best.pred.map((x,i)=>x-alt.pred[i]),se=2*sigma*Math.sqrt(d.reduce((s,x,i)=>s+counts[i]*x*x,0)),certain=alt.loss-best.loss>2.326*se&&se>1e-8;
let methods={logic:best.pred,additive:fit(y,counts,linearHs),lookup:fit(y,counts,lookup)};
for(let [method,pred] of Object.entries(methods))rows.push({seed,regime,n,rank:j+1,true_gate:gate,true_dose:f,method,gate_correct:method==="logic"?+(best.g===gate):0,dose_correct:method==="logic"?+(best.f===f):0,certain:method==="logic"?+certain:0,certain_correct:method==="logic"?+(certain&&best.g===gate):0,mse:loss(pred,t,Array(12).fill(1))/12,overlap_mse:loss(pred.slice(9),t.slice(9),[1,1,1])/3});
}
}
}return rows;
}
const rows=experiment(Number(process.argv[2]||64));const keys=Object.keys(rows[0]);console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
