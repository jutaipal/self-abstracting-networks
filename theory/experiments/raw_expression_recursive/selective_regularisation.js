// Raw quantitative expression from observed sequence-variant words and context.
function experiment(){
 const n=16,N=2200,noise=3,gprob=.3,all=Array.from({length:n},(_,i)=>i),scenarios=["aligned","uniform","unrelated","null"];
 function rng(seed){return ()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296}}
 function norm(r){return Math.sqrt(-2*Math.log(Math.max(r(),1e-12)))*Math.cos(2*Math.PI*r())}
 const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
 function perm(r){let a=all.slice();for(let i=n-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 function sample(r,f,m){let a=[];for(let k=0;k<m;k++){let x=[Math.floor(r()*n),Math.floor(r()*n),Math.floor(r()*n),+(r()<gprob)],t=f(x);a.push({x,t,y:t+noise*norm(r)})}return a}
 // A sequence is a concatenation of three two-base words at supplied positions.
 // The integer codes are lossless encodings of the observed dinucleotides.
 const main=[()=>1,x=>x[3],...Array.from({length:3},(_,j)=>all.map(i=>x=>+(x[j]===i))).flat()];
 function fit(rows,features,lambda=1,sweeps=28,extra=[]){
  let columns=features.map(f=>{let a=[];for(let i=0;i<rows.length;i++){let z=f(rows[i].x);if(z)a.push([i,z])}return a});
  for(let col of extra)columns.push(col);
  let b=new Float64Array(columns.length),pred=new Float64Array(rows.length);b[0]=mean(rows.map(z=>z.y));pred.fill(b[0]);let den=columns.map(c=>c.reduce((s,[i,v])=>s+v*v,0));
  for(let t=0;t<sweeps;t++)for(let j=0;j<columns.length;j++){let l=j===0?0:j<main.length?.5:typeof lambda==='number'?lambda:j<lambda.start?2:lambda.penalty,s=-l*b[j];for(let [i,v] of columns[j])s+=v*(rows[i].y-pred[i]);let d=s/(den[j]+l||1);b[j]+=d;for(let [i,v] of columns[j])pred[i]+=v*d}
  return {b,pred};
 }
 function predict(x,features,b){let v=0;for(let j=0;j<features.length;j++)v+=features[j](x)*b[j];return v}
 function loss(rows,features,b){return mean(rows.map(z=>(z.y-predict(z.x,features,b))**2))}
 function risk(f,features,b){let z=0;for(let a of all)for(let bb of all)for(let c of all)for(let g of [0,1]){let x=[a,bb,c,g];z+=(g?gprob:1-gprob)*(f(x)-predict(x,features,b))**2}return z/n**3}
 function makeRaw(rows){
  let extra=Array.from({length:3*n*n+n**3},()=>[]);
  rows.forEach(({x:[a,b,c,g]},i)=>{if(!g)return;for(let j of [a*n+b,n*n+a*n+c,2*n*n+b*n+c,3*n*n+(a*n+b)*n+c])extra[j].push([i,1])});return extra;
 }
 function rawPred(x,b){let [a,bb,c,g]=x,v=predict(x,main,b);if(g){let k=main.length;v+=b[k+a*n+bb]+b[k+n*n+a*n+c]+b[k+2*n*n+bb*n+c]+b[k+3*n*n+(a*n+bb)*n+c]}return v}
 function trial(seed,scenario){
  let r=rng(seed),p=[perm(r),perm(r),perm(r)],fam=p.map(a=>a.slice(0,8)),neg=fam[0].slice(0,2),pos=fam[0].slice(2),ext=p[0].slice(8,10);
  let a2=all.map(i=>neg.includes(i)?-1:pos.includes(i)||ext.includes(i)?1:0),a3=all.map(i=>scenario==="aligned"?(neg.includes(i)?-3:pos.includes(i)?1:0):scenario==="uniform"?(fam[0].includes(i)?1:0):scenario==="unrelated"?(fam[0].includes(i)?(p[0].indexOf(i)%2?1:-1):0):0);
  let bc=(j,i)=>fam[j].includes(i)?1:-1;
  function truth([a,b,c,g]){return 4*bc(0,a)+3*bc(1,b)+2*bc(2,c)+g*(2.5*a2[a]*bc(1,b)+.8*a3[a]*bc(1,b)*bc(2,c))}
  let S=Array.from({length:4},()=>sample(r,truth,N)),[D1,D2,D3,C]=S,train=D1.concat(D2,D3),full=train.concat(C);
  // Main effect directions learnt from D1 jointly, not provided.
  let f1=fit(D1,main,1),profiles=Array.from({length:3},(_,j)=>{let v=all.map(i=>f1.b[2+j*n+i]),m=mean(v);return v.map(z=>z-m)}),F=profiles.map(v=>v.map(z=>z>0?1:-1)),old=F[0].map(z=>+(z>0));
  let B=x=>F[1][x[1]],CC=x=>F[2][x[2]];
  // Fit one interaction coefficient per A variant with shared B family in D2,
  // simultaneously fitting all additive nuisance effects.
  let pair=all.map(i=>x=>x[3]*+(x[0]===i)*B(x)),pairFit=fit(D2,main.concat(pair),2),ap=all.map(i=>pairFit.b[main.length+i]);
  let Rneg=all.filter(i=>old[i]&&ap[i]<-.65),Rpos=all.filter(i=>old[i]&&!Rneg.includes(i)),Rext=all.filter(i=>!old[i]&&ap[i]>.8);
  let rev=all.map(i=>Rneg.includes(i)?-1:Rpos.includes(i)||Rext.includes(i)?1:0);
  let groups=[Rpos,Rneg,Rext].filter(g=>g.length).map(g=>all.map(i=>+g.includes(i))),ab=x=>x[3]*B(x),abc=x=>ab(x)*CC(x);
  let oldTriple=x=>abc(x)*old[x[0]],revTriple=x=>abc(x)*rev[x[0]],continuous=x=>abc(x)*ap[x[0]];
  let groupPair=groups.map(v=>x=>ab(x)*v[x[0]]),groupTriple=groups.map(v=>x=>abc(x)*v[x[0]]);
  // Third stage row estimates with conditional nuisance and pair terms.
  let rowTriple=all.map(i=>x=>abc(x)*+(x[0]===i)),d3fit=fit(D3,main.concat(pair,rowTriple),4),tp=all.map(i=>d3fit.b[main.length+n+i]);
  let rawGroups=[all.filter(i=>tp[i]>.6),all.filter(i=>tp[i]<-.6)].filter(g=>g.length).map(g=>x=>abc(x)*+g.includes(x[0]));
  let base=main.concat(pair),models={};
  function choose(name,variants){
   let best=null;
   for(let [fs,l,label] of variants){let f=fit(train,fs,l,22),v=loss(C,fs,f.b);if(!best||v<best.v)best={fs,l,label,v}}
   let f=fit(full,best.fs,best.l,35);models[name]={risk:risk(truth,best.fs,f.b),validation:best.v,selection:best.label,columns:best.fs.length};
  }
  let opt=(fs,label,l=2)=>[fs,l,label];
  choose("no_triple",[opt(base,"none")]);
  choose("frozen",[opt(base,"none"),opt(base.concat(oldTriple),"old")]);
  choose("revised",[opt(base,"none"),opt(base.concat(revTriple),"signed"),opt(base.concat(groupTriple),"groups")]);
  choose("overlapping",[opt(base,"none"),opt(base.concat(oldTriple),"old"),opt(base.concat(oldTriple,...groupTriple),"old_groups")]);
  choose("continuous",[opt(base,"none"),opt(base.concat(oldTriple),"old"),opt(base.concat(oldTriple,continuous),"old_continuous"),opt(base.concat(oldTriple,continuous,x=>abc(x)*Math.abs(ap[x[0]])),"old_continuous_abs")]);
  choose("direct_groups",[opt(base,"none"),opt(base.concat(oldTriple,...rawGroups),"direct")]);
  choose("row_shrinkage",[opt(base,"none"),...[2,10,30,100].map(l=>opt(base.concat(rowTriple),"rows_"+l,{start:base.length,penalty:l}))]);
  // Hybrid keeps group structure and includes regularized private deviations.
  choose("overlapping_hybrid",[opt(base,"none"),opt(base.concat(oldTriple),"old"),opt(base.concat(oldTriple,...groupTriple),"groups"),...[10,30,100].map(l=>opt(base.concat(oldTriple,...groupTriple,...rowTriple),"hybrid_"+l,{start:base.length+1+groupTriple.length,penalty:l}))]);
  let extra=makeRaw(train),best=null;
  for(let l of [3,15,60]){let f=fit(train,main,l,22,extra),v=mean(C.map(z=>(z.y-rawPred(z.x,f.b))**2));if(!best||v<best.v)best={l,v}}
  let ff=fit(full,main,best.l,35,makeRaw(full)),rr=0;
  for(let a of all)for(let b of all)for(let c of all)for(let g of [0,1]){let x=[a,b,c,g];rr+=(g?gprob:1-gprob)*(truth(x)-rawPred(x,ff.b))**2}
  models.raw_ridge={risk:rr/n**3,validation:best.v,selection:"ridge_"+best.l,columns:ff.b.length};
  // A strong joint control retains full main and learned pair features,
  // and fits every third-order exact cell with separately tuned ridge.
  function rawThird(rows){let cols=Array.from({length:n**3},()=>[]);rows.forEach(({x:[a,b,c,g]},i)=>{if(g)cols[(a*n+b)*n+c].push([i,1])});return cols}
  function structuredPred(x,b){return predict(x,base,b)+x[3]*b[base.length+(x[0]*n+x[1])*n+x[2]]}
  let sr=rawThird(train),sb=null;
  for(let l of [2,10,40,150]){let f=fit(train,base,{start:base.length,penalty:l},22,sr),v=mean(C.map(z=>(z.y-structuredPred(z.x,f.b))**2));if(!sb||v<sb.v)sb={l,v}}
  let sf=fit(full,base,{start:base.length,penalty:sb.l},35,rawThird(full)),srisk=0;
  for(let a of all)for(let b of all)for(let c of all)for(let g of [0,1]){let x=[a,b,c,g];srisk+=(g?gprob:1-gprob)*(truth(x)-structuredPred(x,sf.b))**2}
  models.structured_ridge={risk:srisk/n**3,validation:sb.v,selection:"ridge_"+sb.l,columns:sf.b.length};
  // report boundary and family accuracy; model selection is predictive, not a formal test.
  return {seed,scenario,familyErrors:F.map((v,j)=>v.filter((z,i)=>z!==bc(j,i)).length),negativeCorrect:Rneg.filter(i=>neg.includes(i)).length,negativeFalse:Rneg.filter(i=>!neg.includes(i)).length,extensionCorrect:Rext.filter(i=>ext.includes(i)).length,extensionFalse:Rext.filter(i=>!ext.includes(i)).length,models};
 }
 let runs=[];for(let scenario of scenarios)for(let seed=23201;seed<=23208;seed++)runs.push(trial(seed,scenario));
 return {config:{n,N,noise,gprob,seeds:[23201,23208]},runs};
}
console.log(JSON.stringify(experiment(),null,2));
