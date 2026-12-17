'use strict';
function experiment(){
const D=256,M=48,N=6000,rows=[],support=[];
function rng(seed){let x=seed>>>0;x=Math.imul(x^(x>>>16),0x45d9f3b);x=Math.imul(x^(x>>>16),0x45d9f3b);x=(x^(x>>>16))>>>0;return()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return(x+.5)/4294967296}}
function normal(r){return Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r())}
function fit(data,bank,pairs=[],lam=1){
 const n=bank.length+pairs.length+1,G=Array.from({length:n},()=>new Float64Array(n)),h=new Float64Array(n),map=new Int32Array(D).fill(-1);
 bank.forEach((j,i)=>map[j]=i+1);
 for(let r=0;r<data.y.length;r++){const x=data.x[r],a=[0];for(const j of data.sparse[r])if(map[j]>=0)a.push(map[j]);for(let j=0;j<pairs.length;j++)if(x[pairs[j][0]]&&x[pairs[j][1]])a.push(1+bank.length+j);
 for(const i of a){h[i]+=data.y[r];for(const j of a)G[i][j]++}}
 for(let i=1;i<n;i++)G[i][i]+=lam;
 for(let i=0;i<n;i++){let v=G[i][i];for(let j=i;j<n;j++)G[i][j]/=v;h[i]/=v;for(let k=0;k<n;k++){if(k===i)continue;v=G[k][i];if(!v)continue;for(let j=i;j<n;j++)G[k][j]-=v*G[i][j];h[k]-=v*h[i]}}
 return {bank:bank.slice(),pairs:pairs.map(p=>p.slice()),coef:Array.from(h)};
}
function pred(m,x){let s=m.coef[0];for(let j=0;j<m.bank.length;j++)s+=m.coef[j+1]*x[m.bank[j]];for(let j=0;j<m.pairs.length;j++){const [a,b]=m.pairs[j];s+=m.coef[1+m.bank.length+j]*x[a]*x[b]}return s}
function residual(data,m){return Float64Array.from(data.y,(y,i)=>y-pred(m,data.x[i]))}
function score(data,r){const c=new Float64Array(D),h=new Float64Array(D),mean=r.reduce((a,b)=>a+b,0)/r.length;for(let i=0;i<r.length;i++)for(const j of data.sparse[i]){c[j]++;h[j]+=r[i]-mean}return Array.from(h,(v,j)=>c[j]>=4?Math.abs(v)/Math.sqrt(Math.max(c[j]*(1-c[j]/r.length),1)):-1)}
function pairCandidates(data,r,bank,allowNew=false){const out=[],mask=new Set(bank),seen=new Set();
 for(const a of bank){const c=new Float64Array(D),h=new Float64Array(D);let na=0,sa=0;for(let i=0;i<r.length;i++)if(data.x[i][a]){na++;sa+=r[i];for(const b of data.sparse[i]){c[b]++;h[b]+=r[i]}}
 for(let b=0;b<D;b++){if(a===b||(!allowNew&&!mask.has(b))||c[b]<8||na-c[b]<4)continue;const key=Math.min(a,b)*D+Math.max(a,b);if(seen.has(key))continue;seen.add(key);out.push({a:Math.min(a,b),b:Math.max(a,b),s:Math.abs(h[b]-c[b]*sa/na)/Math.sqrt(Math.max(c[b]*(1-c[b]/na),1))})}}
 return out.sort((a,b)=>b.s-a.s)
}
function mse(d,m,truth=false){return d.y.reduce((s,y,i)=>s+(pred(m,d.x[i])-(truth?d.truth[i]:y))**2,0)/d.y.length}
function grow(data,recursive){let bank=[],r=data.y;for(let k=0;k<(recursive?4:1);k++){const s=score(data,r);bank.push(...Array.from({length:D},(_,i)=>i).filter(i=>!bank.includes(i)).sort((a,b)=>s[b]-s[a]).slice(0,recursive?16:64));r=residual(data,fit(data,bank,[],5))}return bank}
function extend(A,B,bank,conditional){let m=fit(A,bank);if(conditional){const c=pairCandidates(A,residual(A,m),bank,true),seen=new Set(bank);for(const q of c){if(seen.has(q.a)&&seen.has(q.b))continue;for(const i of [q.a,q.b])if(!seen.has(i)){bank.push(i);seen.add(i)}if(bank.length>=72)break;}m=fit(A,bank)}
 const c=pairCandidates(A,residual(A,m),bank,false).slice(0,16);let pairs=[],best=mse(B,m);for(let k=0;k<6;k++){let bm=null,bq=null;for(const q of c){if(pairs.some(p=>p[0]===q.a&&p[1]===q.b))continue;const t=fit(A,bank,[...pairs,[q.a,q.b]]),v=mse(B,t);if(v<best-.001){best=v;bm=t;bq=[q.a,q.b]}}if(!bm)break;pairs.push(bq);m=bm}return m}
for(const condition of ['enriched','natural'])for(let seed=91001;seed<=91004;seed++){
 const r=rng(seed),ids=Array.from({length:D},(_,i)=>i);for(let i=D-1;i>0;i--){const j=Math.floor(r()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]]}const active=ids.slice(0,M),beta=active.map((_,i)=>i%6===5?0:(r()<.5?-1:1)*(2+2*r())),pairs=[[0,2],[6,12],[24,36]].map(p=>p.map(i=>active[i]).sort((a,b)=>a-b)),nulls=[[1,4],[7,13],[25,37]].map(p=>p.map(i=>active[i]).sort((a,b)=>a-b)),gamma=[5,-5,6],freq=new Float64Array(D).fill(.008);
 active.forEach((j,i)=>freq[j]=.008+.5*(i+1)**(-1.25));
 function sample(n){const x=[],sparse=[],y=[],truth=[];for(let k=0;k<n;k++){const z=Uint8Array.from(freq,p=>r()<p?1:0);if(condition==='enriched')for(const [j,p] of [...pairs,...nulls].entries())if(r()<[.04,.016,.006,.04,.016,.006][j])z[p[0]]=z[p[1]]=1;let t=active.reduce((s,j,i)=>s+beta[i]*z[j],0)+pairs.reduce((s,[a,b],i)=>s+gamma[i]*z[a]*z[b],0);x.push(z);sparse.push(Array.from(z.keys()).filter(j=>z[j]));truth.push(t);y.push(t+2*normal(r))}return{x,sparse,y,truth}}
 const A=sample(N),B=sample(1500),C=sample(2000),one=grow(A,false),rec=grow(A,true);
 for(const [i,[a,b]] of [...pairs,...nulls].entries())support.push({condition,seed,pair:i+1,truth:i<3?gamma[i]:0,train_joint:A.x.reduce((s,x)=>s+x[a]*x[b],0),valid_joint:B.x.reduce((s,x)=>s+x[a]*x[b],0),test_joint:C.x.reduce((s,x)=>s+x[a]*x[b],0)});
 const models={one_pass:fit(A,one),recursive:fit(A,rec),one_pass_pairs:extend(A,B,one.slice(),false),recursive_pairs:extend(A,B,rec.slice(),false),conditional_pairs:extend(A,B,rec.slice(),true),oracle:fit(A,active,pairs)};
 for(const [method,m] of Object.entries(models)){
 const coefficient=j=>{let k=m.bank.indexOf(j);return k<0?0:m.coef[k+1]};
 const interaction=([a,b])=>{let k=m.pairs.findIndex(p=>p[0]===a&&p[1]===b);return k<0?0:m.coef[m.bank.length+1+k]};
 const main=active.map(coefficient),effects=pairs.map(interaction),nullEffects=nulls.map(interaction);
 rows.push({condition,seed,method,risk:mse(C,m,true),test_mse:mse(C,m),main_recovered:beta.filter((v,i)=>v&&main[i]/v>=.5&&main[i]/v<=1.5).length,pair_recovered:gamma.filter((v,i)=>effects[i]/v>=.5&&effects[i]/v<=1.5).length,pair1:effects[0],pair2:effects[1],pair3:effects[2],null_pair_rms:Math.sqrt(nullEffects.reduce((s,v)=>s+v*v,0)/3),false_pairs:m.pairs.filter(([a,b])=>!pairs.some(p=>p[0]===a&&p[1]===b)).length,bank_size:m.bank.length,pair_count:m.pairs.length})
 }
}
const groups={};for(const r of rows)(groups[r.condition+'|'+r.method]??=[]).push(r);
const summary=Object.entries(groups).map(([key,v])=>{const [condition,method]=key.split('|');return {condition,method,...Object.fromEntries(Object.keys(v[0]).filter(k=>!['condition','seed','method'].includes(k)).map(k=>[k,v.reduce((s,r)=>s+r[k],0)/v.length]))}});
return{rows,support,summary}
}
console.log(JSON.stringify(experiment()));
