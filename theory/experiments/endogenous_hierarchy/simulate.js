'use strict';
function experiment(lo=56101,hi=56108){
const d=48,s=16,K=9,delta=.05,arities=[1,2,1,1,1],Q=d*(2+arities.reduce((a,k)=>a+K**k,0)),b=Math.sqrt(2*Math.log(2*Q/delta)),amp=5*b;
function rng(seed){let a=seed>>>0;return()=>{a=(Math.imul(a,1664525)+1013904223)>>>0;return(a+.5)/4294967296}}
function gauss(r){return Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r())}
function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function dot(a,b){let v=0;for(let i=0;i<d;i++)v+=a[i]*b[i];return v}
function canonical(v){let ix=v.findIndex(x=>x!==0);if(ix<0)return v;return v[ix]<0?v.map(x=>-x):v}
function key(v){return Array.from(v,x=>x>0?"+":x<0?"-":"0").join("")}
function parity(v){let p=0;while(v){p^=1;v&=v-1}return p}
function tuple(n,k){let z=[];for(let i=0;i<n**k;i++){let a=[],v=i;for(let j=0;j<k;j++){a.unshift(v%n);v=Math.floor(v/n)}z.push(a)}return z}
function supports(v){return Array.from(v, (x,i)=>[i,x]).filter(a=>a[1])}
function makeDict(r,mode){let ix=shuffle(Array.from({length:d},(_,i)=>i),r).slice(0,s),u=Array.from({length:K},(_,j)=>{let v=new Float64Array(d);for(let i=0;i<s;i++)v[ix[i]]=(parity(i&j)?-1:1)/Math.sqrt(s);return canonical(v)});
if(mode==="overlapping") {let v=u[8].slice();v[ix[3]]*=-1;u[8]=canonical(v)}
if(mode==="near_duplicate"){let v=u[0].slice();v[ix[3]]*=-1;u[8]=canonical(v)}
return u}
function rules(context){return [
 [{in:[0],out:2,a:1},{in:[1],out:3,a:-1}],
 [{in:[2,3],out:context===0?4:7,a:1},{in:[0,2],out:5,a:-1}],
 [{in:[4],out:6,a:1},{in:[5],out:6,a:1}],
 [{in:[6],out:2,a:1}],
 [{in:[7],out:8,a:1}]
]}
function makeObservation(r,u,rule){let sp=u.map(supports),ts=arities.map((k,rel)=>{let a=Float64Array.from({length:d**(k+1)},()=>gauss(r));for(let e of rule[rel]){let c=e.a*amp*Math.sqrt(s);if(k===1){for(let [i,x] of sp[e.in[0]])for(let [j,y] of sp[e.out])a[i*d+j]+=c*x*y}else{for(let [i,x] of sp[e.in[0]])for(let [j,y] of sp[e.in[1]])for(let [l,z] of sp[e.out])a[(i*d+j)*d+l]+=c*x*y*z}}return a});
let anchors=[0,1].map(i=>Float64Array.from({length:d},(_,j)=>amp*Math.sqrt(s)*u[i][j]+gauss(r)));
return {anchors,ts}}
function decode(v){let z=Float64Array.from(v,x=>Math.abs(x)>2*b?Math.sign(x):0),n=z.reduce((a,x)=>a+x*x,0);return n?{u:canonical(z.map(x=>x/Math.sqrt(n))),sign:z.find(x=>x!==0)>0?1:-1}:null}
function contract(t,k,p){let q=new Float64Array(d);let a=supports(p[0]);if(k===1){for(let [i,x] of a)for(let j=0;j<d;j++)q[j]+=x*t[i*d+j]}else{for(let [i,x] of a)for(let [j,y] of supports(p[1]))for(let l=0;l<d;l++)q[l]+=x*y*t[(i*d+j)*d+l]}return q}
function learn(obs){let bank=[],keys=new Map(),queried=new Set(),found=[],overflow=false;function add(u){let k=key(u);if(keys.has(k))return keys.get(k);if(bank.length===K){overflow=true;return -1}let i=bank.length;bank.push(u);keys.set(k,i);return i}
for(let a of obs.anchors){let z=decode(a);if(z)add(z.u)}
let rounds=0;
while(!overflow){let n=bank.length;rounds++;for(let rel=0;rel<arities.length&&!overflow;rel++){for(let t of tuple(n,arities[rel])){let label=rel+":"+t.join(",");if(queried.has(label))continue;queried.add(label);let z=decode(contract(obs.ts[rel],arities[rel],t.map(i=>bank[i])));if(z){let j=add(z.u);if(j<0)break;found.push({rel,in:t.slice(),out:j,a:z.sign})}}}if(bank.length===n)break}
return {bank,found,overflow,rounds,queries:queried.size}}
function truth(rule){let set=new Set([0,1]);let changed=true;while(changed){changed=false;for(let list of rule)for(let e of list)if(e.in.every(i=>set.has(i))&&!set.has(e.out)){set.add(e.out);changed=true}}return set}
function compare(u,rule,fit){let ids=new Map(u.map((v,i)=>[key(v),i])),actual=fit.bank.map(v=>ids.get(key(v))??-1),target=truth(rule),right=actual.filter(v=>target.has(v)).length;
let expected=new Set(rule.flatMap((es,rel)=>es.filter(e=>e.in.every(i=>target.has(i))).map(e=>[rel,e.in.join(","),e.out,e.a].join(":"))));
let found=new Set(fit.found.map(e=>[e.rel,e.in.map(i=>actual[i]).join(","),actual[e.out],e.a].join(":")));let correct=[...found].filter(x=>expected.has(x)).length;
let maxLeak=0,maxCoherence=0;for(let i=0;i<K;i++)for(let j=0;j<i;j++)maxCoherence=Math.max(maxCoherence,Math.abs(dot(u[i],u[j])));
for(let rel=0;rel<arities.length;rel++)for(let t of tuple(K,arities[rel])){let c=new Float64Array(d);for(let e of rule[rel]){if(e.in.every((i,j)=>i===t[j]))continue;let a=e.a*amp*Math.sqrt(s);for(let j=0;j<t.length;j++)a*=dot(u[t[j]],u[e.in[j]]);for(let i=0;i<d;i++)c[i]+=a*u[e.out][i]}for(let x of c)maxLeak=Math.max(maxLeak,Math.abs(x)/b)}
return {target:[...target].sort((a,b)=>a-b),actual:actual.sort((a,b)=>a-b),vertex_tp:right,vertex_fp:actual.length-right,vertex_fn:target.size-right,rule_tp:correct,rule_fp:found.size-correct,rule_fn:expected.size-correct,queries:fit.queries,rounds:fit.rounds,overflow:fit.overflow,maxLeakOverB:maxLeak,maxCoherence,exact:right===target.size&&actual.length===target.size&&correct===expected.size&&found.size===expected.size&&!fit.overflow}}
let rows=[];
for(let seed=lo;seed<=hi;seed++)for(let mode of ["orthogonal_overlap","overlapping","near_duplicate"]){let r=rng(seed),u=makeDict(r,mode);for(let context=0;context<2;context++){let rule=rules(context),obs=makeObservation(r,u,rule),fit=learn(obs);rows.push({seed,mode,context,...compare(u,rule,fit)})}}
let summary=[];for(let mode of ["orthogonal_overlap","overlapping","near_duplicate"]){let z=rows.filter(x=>x.mode===mode);summary.push({mode,n:z.length,exact:z.filter(x=>x.exact).length,maxLeakOverB:Math.max(...z.map(x=>x.maxLeakOverB)),maxCoherence:Math.max(...z.map(x=>x.maxCoherence)),meanFalseRules:z.reduce((a,x)=>a+x.rule_fp,0)/z.length,meanMissingRules:z.reduce((a,x)=>a+x.rule_fn,0)/z.length,meanQueries:z.reduce((a,x)=>a+x.queries,0)/z.length})}
return {d,s,K,Q,b,amp,rows,summary}}
if(typeof process!=="undefined")console.log(JSON.stringify(experiment(Number(process.argv[2]||56101),Number(process.argv[3]||56108)),null,2));
