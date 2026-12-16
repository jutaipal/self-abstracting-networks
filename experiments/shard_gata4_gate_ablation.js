// Real-data grouped holdout feature selection benchmark. Node.js, no dependencies.
function experiment(dna,bio,seeds=4){
function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s};
function makeData(type){
 let rows=[],groups=[],names=[],features=[];
 function addGroup(name,ids){groups.push(ids);names.push(name)}
 if(type==="gata4"){
 let seqs=new Map(),comp={A:"T",T:"A",C:"G",G:"C"},rc=s=>[...s].reverse().map(x=>comp[x]).join(""),codes={A:[1,1,1],C:[1,-1,-1],G:[-1,1,-1],T:[-1,-1,1]};
 for(let line of dna.trim().split(/\r?\n/).slice(1)){let [s,v]=line.split(/\s+/);if(!/^[ACGT]{10}$/.test(s)||!Number.isFinite(+v))continue;let t=seqs.get(s)||[0,0];t[0]+=+v;t[1]++;seqs.set(s,t)}
 for(let i=0;i<10;i++)addGroup("pos"+i,Array.from({length:3},(_,j)=>i*3+j));
 let pairs=[];for(let i=0;i<10;i++)for(let j=i+1;j<Math.min(10,i+3);j++){let k=30+9*pairs.length;pairs.push([i,j]);addGroup("pair"+i+"_"+j,Array.from({length:9},(_,q)=>k+q))}
 let ng=30+9*pairs.length;addGroup("GATA_core",[ng]);let flanks=[0,1,2,7,8,9];for(let i of flanks){let k=ng+1+flanks.indexOf(i)*3;addGroup("GATA_gate_pos"+i,[k,k+1,k+2])}
 for(let [s,[sum,n]] of seqs){let c=[...s].map(x=>codes[x]),x=c.flat();for(let [i,j] of pairs)for(let a of c[i])for(let b of c[j])x.push(a*b);let gate=+(s.slice(3,7)==="GATA");x.push(gate);for(let i of flanks)for(let a of c[i])x.push(gate*a);rows.push({key:s<rc(s)?s:rc(s),x:Float64Array.from(x),y:sum/n})}
 }else{
 for(let i=0;i<9;i++)addGroup("main"+i,[i,9+i]);
 let pairs=[];for(let i=0;i<9;i++)for(let j=i+1;j<9;j++){addGroup("pair"+i+"_"+j,[18+pairs.length]);pairs.push([i,j])}
 for(let line of bio.trim().split(/\r?\n/).slice(1)){let a=line.split(","),v=a.slice(2,11).map(Number);if(v.length!==9||v.some(x=>!Number.isFinite(x)||x<1||x>10)||!["benign","malignant"].includes(a[11]))continue;let x=v.map(t=>(t-5.5)/4.5);rows.push({key:a[1],x:Float64Array.from([...x,...x.map(t=>t*t),...pairs.map(([i,j])=>x[i]*x[j])]),y:+(a[11]==="malignant")})}
 }return {rows,groups,names}
}
function stats(rows,d){let A=Array.from({length:d},()=>new Float64Array(d)),b=new Float64Array(d),yy=0;for(let {x,y} of rows){yy+=y*y;for(let i=0;i<d;i++){b[i]+=x[i]*y;for(let j=0;j<=i;j++)A[i][j]+=x[i]*x[j]}}for(let i=0;i<d;i++)for(let j=0;j<i;j++)A[j][i]=A[i][j];return {A,b,yy,n:rows.length}}
function inv(A){let n=A.length,M=A.map((a,i)=>Float64Array.from([...a,...Array.from({length:n},(_,j)=>+(i===j))]));for(let j=0;j<n;j++){let v=M[j][j];if(!(v>1e-12))return null;for(let k=j;k<2*n;k++)M[j][k]/=v;for(let i=0;i<n;i++)if(i!==j){let q=M[i][j];for(let k=j;k<2*n;k++)M[i][k]-=q*M[j][k]}}return M.map(a=>a.slice(n))}
function fit(s,ix,lambda){let w=new Float64Array(s.b.length);if(!ix.length)return w;let I=inv(ix.map(i=>ix.map(j=>s.A[i][j]+(i===j?lambda:0))));if(!I)throw Error("singular");let b=ix.map(i=>s.b[i]);ix.forEach((i,j)=>w[i]=dot(I[j],b));return w}
function loss(s,w){return Math.max(0,s.yy-2*dot(s.b,w)+w.reduce((v,x,i)=>v+x*dot(s.A[i],w),0))}
function pool(A,B){return {A:A.A.map((a,i)=>a.map((v,j)=>v+B.A[i][j])),b:A.b.map((v,i)=>v+B.b[i]),yy:A.yy+B.yy,n:A.n+B.n}}
function partial(s,lambda){let I=inv(s.A.map((a,i)=>a.map((v,j)=>v+(i===j?lambda:0)))),w=Float64Array.from(I,a=>dot(a,s.b)),df=s.b.length-lambda*I.reduce((v,a,i)=>v+a[i],0),sig2=loss(s,w)/Math.max(1,s.n-df),se=I.map((a,i)=>Math.sqrt(Math.max(1e-12,sig2*(a[i]-lambda*dot(a,a)))));return {w,se,z:w.map((v,i)=>v/se[i]),I,sig2}}
function greedy(A,B,max=80){let d=A.b.length,ix=[],active=new Set(),w=new Float64Array(d),res=A.b.slice(),V=A.A.map(a=>a.slice()),path=[[]],best=[],bl=loss(B,w);for(let k=0;k<Math.min(d,max);k++){let j=-1,score=-1;for(let i=0;i<d;i++)if(!active.has(i)&&V[i][i]>1e-8){let q=res[i]**2/V[i][i];if(q>score){score=q;j=i}}if(j<0)break;ix.push(j);active.add(j);let c=Float64Array.from(V,a=>a[j]),den=c[j],r=res[j];for(let i=0;i<d;i++){res[i]-=c[i]*r/den;for(let t=0;t<d;t++)V[i][t]-=c[i]*c[t]/den}w=fit(A,ix,1e-5);path.push(ix.slice());let l=loss(B,w);if(l<bl){bl=l;best=ix.slice()}}return {path,best}}
function lasso(s,l,w0=null){let w=w0?w0.slice():new Float64Array(s.b.length),r=s.b.map((v,i)=>v-dot(s.A[i],w));for(let it=0;it<80;it++){let max=0;for(let j=0;j<w.length;j++){let z=r[j]+s.A[j][j]*w[j],q=Math.sign(z)*Math.max(0,Math.abs(z)-l)/(s.A[j][j]+1e-8),v=q-w[j];max=Math.max(max,Math.abs(v));if(Math.abs(v)<1e-12)continue;w[j]=q;for(let k=0;k<w.length;k++)r[k]-=s.A[k][j]*v}if(max<1e-7)break}return w}
function metrics(rows,w,my,sy,type){let p=rows.map(r=>dot(r.x,w)*sy+my),y=rows.map(r=>r.y*sy+my),m=y.reduce((a,b)=>a+b,0)/y.length,mp=p.reduce((a,b)=>a+b,0)/p.length;let mse=0,tot=0,pp=0,py=0,brier=0,acc=0;for(let i=0;i<y.length;i++){mse+=(y[i]-p[i])**2;tot+=(y[i]-m)**2;pp+=(p[i]-mp)**2;py+=(p[i]-mp)*(y[i]-m);brier+=(y[i]-Math.max(0,Math.min(1,p[i])))**2;acc+=+(+(p[i]>=.5)===y[i])}return {mse:mse/y.length,r2:1-mse/tot,pearson:py/Math.sqrt(pp*tot),brier:type==="biopsy"?brier/y.length:0,accuracy:type==="biopsy"?acc/y.length:0}}
let out=[],meta=[];
for(let type of ["gata4"]){let {rows}=makeData(type);rows=rows.map(t=>({...t,gate:t.x[183],x:Float64Array.from([...t.x.slice(0,30),...t.x.slice(183)])}));let d=rows[0].x.length,keys=[...new Set(rows.map(r=>r.key))];meta.push({type,rows:rows.length,groups:keys.length,d});
for(let seed=0;seed<seeds;seed++){
 let r=rng(42117+(seed+8)*271),order=shuffle(keys.slice(),r),testSet=new Set(order.slice(0,Math.floor(.25*keys.length))),rest=order.slice(testSet.size);
 for(let size of (type==="gata4"?[600,2400]:[240,400])){
 let chosen=rest.slice(0,Math.min(size,rest.length)),ka=new Set(chosen.slice(0,Math.floor(chosen.length/2))),kb=new Set(chosen.slice(ka.size)),a0=rows.filter(t=>ka.has(t.key)),b0=rows.filter(t=>kb.has(t.key)),t0=rows.filter(t=>testSet.has(t.key));
 let mx=new Float64Array(d),sd=new Float64Array(d),my=a0.reduce((s,t)=>s+t.y,0)/a0.length,sy=Math.sqrt(a0.reduce((s,t)=>s+(t.y-my)**2,0)/a0.length);
 for(let t of a0)for(let i=0;i<d;i++)mx[i]+=t.x[i]/a0.length;for(let t of a0)for(let i=0;i<d;i++)sd[i]+=(t.x[i]-mx[i])**2/a0.length;sd=sd.map(v=>Math.max(.05,Math.sqrt(v)));
 const normRows=a=>a.map(t=>({x:t.x.map((v,i)=>(v-mx[i])/sd[i]),y:(t.y-my)/sy}));

 let A=stats(normRows(a0),d),B=stats(normRows(b0),d),C=pool(A,B),test=normRows(t0),all=Array.from({length:d},(_,i)=>i),base=all.slice(0,31),models={},selectedGroups={};
 // Separate conditional contrasts: coefficients in the shared + gate-particular
 // model, computed on two independent data splits before final weights.
 let pa=partial(A,.005*A.n),pb=partial(B,.005*B.n);
 let gates=Array.from({length:6},(_,i)=>[31+3*i,32+3*i,33+3*i]);
 let ev=gates.map((ix,i)=>{let a=ix.map(j=>pa.z[j]),b=ix.map(j=>pb.z[j]),n=Math.sqrt(dot(a,a));return {i,ix,z1:n,z2:dot(a,b)/Math.max(n,1e-9)}});
 function tuned(name,ix){let best=Infinity,lam=0;for(let l of [.0001,.001,.01,.05,.2,1]){let w=fit(A,ix,l*A.n),v=loss(B,w);if(v<best){best=v;lam=l}}models[name]=fit(C,ix,lam*C.n);selectedGroups[name]=ix.filter(j=>j>=31).length/3}
 tuned("ungated_main",all.slice(0,30));tuned("core_intercept",base);tuned("all_gate_flanks",all);
 for(let [name,za,zb] of [["gate_evidence",2.5,1.5],["gate_evidence_loose",1.5,.75]]){
 let g=ev.filter(t=>t.z1>za&&t.z2>zb);tuned(name,[...base,...g.flatMap(t=>t.ix)]);
 // Same block count, marginal training SSE gain after common baseline.
 let p=fit(A,base,.005*A.n),ranking=gates.map(ix=>({ix,gain:loss(A,p)-loss(A,fit(A,[...base,...ix],.005*A.n))})).sort((a,b)=>b.gain-a.gain);
 tuned(name+"_loss_matched",[...base,...ranking.slice(0,g.length).flatMap(t=>t.ix)]);
 }
 // Exact six-block subset search by held-out MSE (strong small-space control).
 let best=Infinity,bix=base,bl=0;
 for(let mask=0;mask<64;mask++){let ix=[...base,...gates.filter((_,i)=>mask>>i&1).flat()];for(let l of [.001,.01,.05,.2]){let w=fit(A,ix,l*A.n),v=loss(B,w);if(v<best){best=v;bix=ix;bl=l}}}
 models.exhaustive_blocks=fit(C,bix,bl*C.n);selectedGroups.exhaustive_blocks=bix.filter(j=>j>=31).length/3;
 // Soft evidence weights on gated flank blocks, all other weights unchanged.
 let penalty=new Float64Array(d).fill(1);for(let t of ev){let p=t.z1>2.5&&t.z2>1.5?.25:t.z1>1.5&&t.z2>.75?.5:2;for(let j of t.ix)penalty[j]=p}
 function adaptive(S,l){let I=inv(S.A.map((a,i)=>a.map((v,j)=>v+(i===j?l*S.n*penalty[i]:0))));return Float64Array.from(I,a=>dot(a,S.b))}
 best=Infinity;bl=0;for(let l of [.0001,.001,.01,.05,.2,1]){let w=adaptive(A,l),v=loss(B,w);if(v<best){best=v;bl=l}}models.gate_soft=adaptive(C,bl);selectedGroups.gate_soft=6;
 for(let [method,w] of Object.entries(models)){let m=metrics(test,w,my,sy,type),gateOn=metrics(test.filter((_,i)=>t0[i].gate),w,my,sy,type),gateOff=metrics(test.filter((_,i)=>!t0[i].gate),w,my,sy,type);out.push({type,seed:seed+8,size,method,nTrain:C.n,nTest:test.length,nGateTest:t0.filter(t=>t.gate).length,gateGroups:selectedGroups[method],gateOnMSE:gateOn.mse,gateOffMSE:gateOff.mse,features:Array.from(w).filter(v=>Math.abs(v)>1e-7).length,...m})}
 }
}
}
return {rows:out,meta}
}
const fs=require("fs");const {rows,meta}=experiment(fs.readFileSync(process.argv[2],"utf8"),fs.readFileSync(process.argv[3],"utf8"),Number(process.argv[4]||12));const keys=Object.keys(rows[0]);console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));console.error(JSON.stringify(meta));
