// Orthogonal gated context sufficient-statistic model; no raw data required.
function experiment(seeds=96){
const C=48,K=112,T=32,sigma=2;
function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
let rows=[];
for(let seed=0;seed<seeds;seed++)for(let task of ["clean","fog","stable_proxy"]){
let r=rng(87119+seed*271),features=[];
for(let j=0;j<K;j++){
let causal=j<T,rank=j+1,active=causal?(j<4?C:Math.max(4,Math.round(C*(4/rank)**1.25))):j<80?12+Math.floor(r()*25):8+Math.floor(r()*24);
let ctx=shuffle(Array.from({length:C},(_,i)=>i),r).slice(0,active),beta=causal?2.4*rank**(-.65)*(r()<.5?-1:1):0,sign=r()<.5?-1:1;
let A=ctx.map((c,i)=>({c,a:i%3!==1,b:i%3!==0,d:.5+r()})); // OR support; both on for every third pattern
let nuisance=!causal&&j<80&&task!=="clean";
let stable=task==="stable_proxy"&&j>=T&&j<T+4;
let train=A.map(q=>beta+(nuisance?(stable?sign*.65:sign*.38+1.0*normal(r)):0));
features.push({causal,rank,beta,A,train,stable});
}
for(let n of [64,256,1024]){
let se=sigma/Math.sqrt(n),stats=features.map(f=>{
let {A,train}=f,y=A.map((a,i)=>a.d*train[i]+se*normal(r)),v=A.map((a,i)=>a.d*train[i]+se*normal(r)),den=A.reduce((s,a)=>s+a.d*a.d,0),b=A.reduce((s,a,i)=>s+a.d*y[i],0)/den,q=A.reduce((s,a,i)=>s+((y[i]-a.d*b)/se)**2,0),z=b*Math.sqrt(den)/se,df=A.length-1;
let vl=A.reduce((s,a,i)=>s+a.d*v[i],0)/den,vg=den*(2*b*vl-b*b)/C;
let qlimit=df+3*Math.sqrt(2*df)+6; // heuristic conservative heterogeneity threshold
return {b,den,z,q,qlimit,vg,vl,gain:den*b*b/C,valid:Math.abs(z)>3.5&&Math.sign(z)*vl*Math.sqrt(den)/se>2.5,stable:q<=qlimit}
});
let order=Array.from({length:K},(_,i)=>i).sort((i,j)=>stats[j].gain-stats[i].gain),support=order.filter(i=>stats[i].valid&&stats[i].stable),globalSig=order.filter(i=>stats[i].valid);
let best=-Infinity,bestk=0,g=0;for(let k=0;k<=K;k++){if(k)g+=stats[order[k-1]].vg;if(g>best){best=g;bestk=k}}
let models={global_32:order.slice(0,T),global_matched:order.slice(0,support.length),global_cv:order.slice(0,bestk),global_significant:globalSig,feature_evidence:support,all:order};
for(let [method,ix] of Object.entries(models)){
 let set=new Set(ix),hit=0,tail=0,fp=0,stableFP=0,trainMSE=0,newMSE=0,conditionalMSE=0;
 for(let i=0;i<K;i++){let f=features[i],s=stats[i],b=set.has(i)?s.b:0;if(set.has(i)){if(f.causal){hit++;if(i>=16)tail++}else{fp++;if(f.stable)stableFP++}}
 for(let j=0;j<f.A.length;j++){let d=f.A[j].d;trainMSE+=d*d*(f.train[j]-b)**2/C;newMSE+=d*d*(f.beta-b)**2/C}
 if(f.causal)conditionalMSE+=(f.beta-b)**2/T;
 }
 rows.push({seed,task,n,method,hit,tail,fp,stableFP,trainMSE,newMSE,conditionalMSE,count:ix.length});
}
 // Trajectory: fixed candidate list vs evidence-conditioned priority, same cap.
 for(let k of [4,8,16,24,32])for(let [method,ix] of [["global_climb",order.slice(0,k)],["feature_climb",support.slice(0,k)]]){
 let set=new Set(ix),hit=ix.filter(i=>i<T).length,tail=ix.filter(i=>i>=16&&i<T).length,fp=ix.length-hit,stableFP=ix.filter(i=>features[i].stable).length,trainMSE=0,newMSE=0,conditionalMSE=0;
 for(let i=0;i<K;i++){let f=features[i],s=stats[i],b=set.has(i)?s.b:0;for(let j=0;j<f.A.length;j++){let d=f.A[j].d;trainMSE+=d*d*(f.train[j]-b)**2/C;newMSE+=d*d*(f.beta-b)**2/C}if(f.causal)conditionalMSE+=(f.beta-b)**2/T;}
 rows.push({seed,task,n,method:method+"_"+k,hit,tail,fp,stableFP,trainMSE,newMSE,conditionalMSE,count:ix.length});
 }
}
}
return rows}
const rows=experiment(Number(process.argv[2]||96));const keys=Object.keys(rows[0]);console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
