'use strict';
function confirm(records){
const d=48,s=16,K=9,arities=[1,2,1,1,1],Q=d*(2+arities.reduce((a,k)=>a+K**k,0)),b=Math.sqrt(2*Math.log(2*Q/.05)),amp=5*b;
function rng(seed){let a=seed>>>0;return()=>{a=(Math.imul(a,1664525)+1013904223)>>>0;return(a+.5)/4294967296}}
function gauss(r){return Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r())}
function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function dot(a,b){return a.reduce((v,x,i)=>v+x*b[i],0)}
function canonical(v){let ix=v.findIndex(x=>x!==0);return ix>=0&&v[ix]<0?v.map(x=>-x):v}
function key(v){return Array.from(v,x=>x>0?"+":x<0?"-":"0").join("")}
function parity(v){let p=0;while(v){p^=1;v&=v-1}return p}
function makeDict(seed,mode){let r=rng(seed),ix=shuffle(Array.from({length:d},(_,i)=>i),r).slice(0,s),u=Array.from({length:K},(_,j)=>{let v=new Float64Array(d);for(let i=0;i<s;i++)v[ix[i]]=(parity(i&j)?-1:1)/Math.sqrt(s);return canonical(v)});if(mode!=="orthogonal_overlap"){let v=u[mode==="near_duplicate"?0:8].slice();v[ix[3]]*=-1;u[8]=canonical(v)}return u}
function rules(c){return [[{in:[0],out:2,a:1},{in:[1],out:3,a:-1}],[{in:[2,3],out:c===0?4:7,a:1},{in:[0,2],out:5,a:-1}],[{in:[4],out:6,a:1},{in:[5],out:6,a:1}],[{in:[6],out:2,a:1}],[{in:[7],out:8,a:1}]]}
function support(v){return Array.from(v,(x,i)=>[i,x]).filter(a=>a[1])}
function inv(A){let n=A.length,M=A.map((x,i)=>[...x,...Array.from({length:n},(_,j)=>+(i===j))]);for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[p][i]))p=j;[M[i],M[p]]=[M[p],M[i]];let x=M[i][i];if(Math.abs(x)<1e-10)throw Error("singular bank");M[i]=M[i].map(v=>v/x);for(let j=0;j<n;j++)if(j!==i){let f=M[j][i];M[j]=M[j].map((v,k)=>v-f*M[i][k])}}return M.map(v=>v.slice(n))}
function dual(u){let G=inv(u.map(a=>u.map(b=>dot(a,b))));return G.map((a,i)=>Float64Array.from({length:d},(_,j)=>a.reduce((v,x,k)=>v+x*u[k][j],0)))}
function tuple(n,k){return Array.from({length:n**k},(_,i)=>{let a=[];for(let j=0;j<k;j++){a.unshift(i%n);i=Math.floor(i/n)}return a})}
function data(r,u,es){let sp=u.map(support);return arities.map((k,rel)=>{let a=Float64Array.from({length:d**(k+1)},()=>gauss(r));for(let e of es[rel]){let c=e.a*amp*Math.sqrt(s);if(k===1){for(let [i,x] of sp[e.in[0]])for(let [j,y] of sp[e.out])a[i*d+j]+=c*x*y}else{for(let [i,x] of sp[e.in[0]])for(let [j,y] of sp[e.in[1]])for(let [l,z] of sp[e.out])a[(i*d+j)*d+l]+=c*x*y*z}}return a})}
function query(t,k,p){let q=new Float64Array(d);if(k===1){for(let [i,x] of support(p[0]))for(let j=0;j<d;j++)q[j]+=x*t[i*d+j]}else{for(let [i,x] of support(p[0]))for(let [j,y] of support(p[1]))for(let l=0;l<d;l++)q[l]+=x*y*t[(i*d+j)*d+l]}return q}
let out=[];for(let rec of records){if(rec.actual.includes(-1)||rec.vertex_fp||rec.vertex_fn)continue;let u=makeDict(rec.seed,rec.mode),idx=rec.actual,bank=idx.map(i=>u[i]),V=dual(bank),es=rules(rec.context),T=data(rng(rec.seed+100000+rec.context*1000),u,es),expected=new Set(es.flatMap((list,r)=>list.filter(e=>e.in.every(i=>idx.includes(i))).map(e=>[r,e.in.join(","),e.out,e.a].join(":")))),keys=new Map(u.map((v,i)=>[key(v),i]));
for(let method of ["matched","dual"]){let queryBank=method==="matched"?bank:V,found=new Set(),maxNoiseScale=0;for(let r=0;r<arities.length;r++)for(let t of tuple(bank.length,arities[r])){let p=t.map(i=>queryBank[i]),norm=p.reduce((a,v)=>a*Math.sqrt(dot(v,v)),1);maxNoiseScale=Math.max(maxNoiseScale,norm);let q=query(T[r],arities[r],p),threshold=method==="matched"?2*b:b*norm;let z=q.map(x=>Math.abs(x)>threshold?Math.sign(x):0),first=z.find(x=>x!==0);if(first){let j=keys.get(key(canonical(z)))??-1;found.add([r,t.map(i=>idx[i]).join(","),j,first].join(":"))}}
let tp=[...found].filter(x=>expected.has(x)).length;out.push({seed:rec.seed,mode:rec.mode,context:rec.context,method,tp,fp:found.size-tp,fn:expected.size-tp,maxNoiseScale,exact:tp===expected.size&&tp===found.size})}}
let summary=[];for(let mode of [...new Set(out.map(x=>x.mode))])for(let method of ["matched","dual"]){let z=out.filter(x=>x.mode===mode&&x.method===method);summary.push({mode,method,n:z.length,exact:z.filter(x=>x.exact).length,fp:z.reduce((a,x)=>a+x.fp,0),fn:z.reduce((a,x)=>a+x.fn,0),maxNoiseScale:Math.max(...z.map(x=>x.maxNoiseScale))})}return {rows:out,summary}}
if(typeof process!=="undefined")console.log(JSON.stringify(confirm(require("./results.json").rows),null,2));
