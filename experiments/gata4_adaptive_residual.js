// Node.js, no dependencies. Arguments: PBM TSV, seeds. Sparse residual indices are fixed after discovery.
function experiment(raw,seeds=6){
const C=8,K=6,D=4*K,R=3,NT=12;
function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s};
const rc=s=>s.split("").reverse().map(c=>"TGCA"["ACGT".indexOf(c)]).join("");
const key=s=>s<rc(s)?s:rc(s);
const parse=s=>{let m=new Map();for(let l of s.trim().split("\n").slice(1)){let [seq,v]=l.split("\t"),y=+v;if(!/^[ACGT]{10}$/.test(seq)||!Number.isFinite(y))continue;let k=key(seq);if(!m.has(k))m.set(k,[]);m.get(k).push(y)}return [...m].map(([seq,a])=>({seq,x:Uint8Array.from(seq,c=>"ACGT".indexOf(c)),y:a.reduce((s,v)=>s+v,0)/a.length}))};
const a=parse(raw[0]);
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function correlation(a,b){let n=a.length,am=a.reduce((s,v)=>s+v,0)/n,bm=b.reduce((s,v)=>s+v,0)/n,x=0,y=0,z=0;for(let i=0;i<n;i++){let p=a[i]-am,q=b[i]-bm;x+=p*q;y+=p*p;z+=q*q}return x/Math.sqrt(y*z)}
function ranks(a){let ix=a.map((_,i)=>i).sort((i,j)=>a[i]-a[j]),r=Array(a.length);for(let i=0;i<ix.length;){let j=i+1;while(j<ix.length&&a[ix[j]]===a[ix[i]])j++;for(let k=i;k<j;k++)r[ix[k]]=(i+j-1)/2;i=j}return r}
function model(rank,r){let n=rank?C*rank+rank*D:C*D;let p=new Float64Array(n+C+C+1);for(let i=0;i<n;i++)p[i]=normal(r)*(rank?.18:.12);for(let i=n+C;i<n+2*C;i++)p[i]=normal(r)*.12;return {rank,n,p}}
function weights(m){if(!m.rank)return m.p.subarray(0,C*D);let w=new Float64Array(C*D),r=m.rank;for(let c=0;c<C;c++)for(let j=0;j<D;j++){for(let k=0;k<r;k++)w[c*D+j]+=m.p[c*r+k]*m.p[C*r+k*D+j];if(m.residual)w[c*D+j]+=m.p[C*r+r*D+c*D+j]}if(m.mask)for(let k=0;k<m.mask.length;k++)w[m.mask[k]]+=m.p[C*r+r*D+k];return w}
function forward(m,w,x,grad,dy){let p=m.p,n=m.n,out=p[n+2*C],h=new Float64Array(C),pos=new Int8Array(C),rev=new Int8Array(C);
for(let c=0;c<C;c++){let best=0,bi=-1,br=0;for(let s=0;s<=10-K;s++)for(let f=0;f<2;f++){let v=p[n+c];for(let j=0;j<K;j++)v+=w[c*D+j*4+(f?3-x[9-s-j]:x[s+j])];if(v>best){best=v;bi=s;br=f}}h[c]=best;pos[c]=bi;rev[c]=br;out+=best*p[n+C+c]}
if(grad){let e=out-dy;grad.p[n+2*C]+=e;for(let c=0;c<C;c++){grad.p[n+C+c]+=e*h[c];if(pos[c]<0)continue;let d=e*p[n+C+c];grad.p[n+c]+=d;for(let j=0;j<K;j++)grad.w[c*D+j*4+(rev[c]?3-x[9-pos[c]-j]:x[pos[c]+j])]+=d}}
return out}
function train(m,data,epochs,seed,anneal=false){let rng2=rng(seed),p=m.p,ma=new Float64Array(p.length),va=new Float64Array(p.length),t=0;for(let e=0;e<epochs;e++){let list=shuffle(data,rng2);for(let off=0;off<list.length;off+=32){let g={p:new Float64Array(p.length),w:new Float64Array(C*D)},w=weights(m),end=Math.min(off+32,list.length);for(let i=off;i<end;i++)forward(m,w,list[i].x,g,list[i].target);
if(m.rank){let r=m.rank;for(let c=0;c<C;c++)for(let k=0;k<r;k++)for(let j=0;j<D;j++){let v=g.w[c*D+j];g.p[c*r+k]+=v*p[C*r+k*D+j];g.p[C*r+k*D+j]+=v*p[c*r+k]}if(m.residual)g.p.set(g.w,C*r+r*D);if(m.mask)for(let k=0;k<m.mask.length;k++)g.p[C*r+r*D+k]=g.w[m.mask[k]];}else g.p.set(g.w);
t++;for(let i=0;i<p.length;i++){let v=g.p[i]/(end-off)+.001*p[i];ma[i]=.9*ma[i]+.1*v;va[i]=.999*va[i]+.001*v*v;p[i]-=.008*(ma[i]/(1-.9**t))/(Math.sqrt(va[i]/(1-.999**t))+1e-8)}
if(m.residual&&anneal){let a=C*m.rank+m.rank*D,scale=Math.max(0,1-(e+1)/epochs)/Math.max(1e-12,1-e/epochs);if(end===list.length){for(let i=a;i<m.n;i++)p[i]*=scale;}}
}}return m}
function clone(m){return {...m,p:m.p.slice()}}
function norm(v){let d=Math.sqrt(dot(v,v))||1;return v.map(x=>x/d)}
function canonical(m){
let q=clone(m);if(q.rank)throw Error("canonical expects dense");
for(let c=0;c<C;c++)for(let j=0;j<K;j++){let off=c*D+j*4,avg=0;for(let b=0;b<4;b++)avg+=q.p[off+b]/4;for(let b=0;b<4;b++)q.p[off+b]-=avg;q.p[q.n+c]+=avg;}return q;
}
function rewrite(m,r,random,rank=R){let w=weights(m),vs=[];for(let k=0;k<rank;k++){let v=Float64Array.from({length:D},()=>normal(r));for(let it=0;it<(random?1:40);it++){if(!random){let a=Float64Array.from({length:C},(_,c)=>dot(w.subarray(c*D,c*D+D),v));v=Float64Array.from({length:D},(_,j)=>a.reduce((s,x,c)=>s+x*w[c*D+j],0))}for(let u of vs){let d=dot(v,u);for(let j=0;j<D;j++)v[j]-=d*u[j]}v=norm(v)}vs.push(v)}
let q=model(rank,r);for(let k=0;k<rank;k++){q.p.set(vs[k],C*rank+k*D);for(let c=0;c<C;c++)q.p[c*rank+k]=dot(w.subarray(c*D,c*D+D),vs[k])}q.p.set(m.p.subarray(m.n),q.n);return q}
function sparse(m,r,k){
let q=rewrite(m,r,false,3),w=weights(m),w0=weights(q),delta=w.map((v,i)=>v-w0[i]),mask=Array.from(delta.keys()).sort((i,j)=>Math.abs(delta[j])-Math.abs(delta[i])).slice(0,k),n=q.n+k,p=new Float64Array(n+C+C+1);
p.set(q.p.subarray(0,q.n));for(let i=0;i<k;i++)p[q.n+i]=delta[mask[i]];p.set(q.p.subarray(q.n),n);return {rank:3,n,p,mask};
}
function cost(m){return m.p.length+(m.mask?m.mask.length*Math.ceil(Math.log2(C*D))/16:0);}
function metric(m,data){let w=weights(m),p=data.map(d=>forward(m,w,d.x)),y=data.map(d=>d.y);return [correlation(p,y),correlation(ranks(p),ranks(y))]}
function valLoss(m,data){let w=weights(m);return data.reduce((s,d)=>s+(forward(m,w,d.x)-d.target)**2,0)/data.length}
let rows=[];
for(let seed=0;seed<seeds;seed++){
let r=rng(173+(seed+14)*100),group=s=>{let k=s.slice(3,7),rev=rc(k);return k<rev?k:rev},groups=shuffle([...new Set(a.map(d=>group(d.seq)))],r),gtrain=new Set(groups.slice(0,Math.floor(groups.length*.65))),gval=new Set(groups.slice(Math.floor(groups.length*.65),Math.floor(groups.length*.8))),data=shuffle(a.filter(d=>gtrain.has(group(d.seq))),r).slice(0,1000),val=shuffle(a.filter(d=>gval.has(group(d.seq))),r).slice(0,350),test=a.filter(d=>!gtrain.has(group(d.seq))&&!gval.has(group(d.seq)));
if(data.length<1000||val.length<100||test.length<100)throw Error("insufficient groups");
let first=data.slice(0,500),mean=first.reduce((s,d)=>s+d.y,0)/first.length,sd=Math.sqrt(first.reduce((s,d)=>s+(d.y-mean)**2,0)/first.length);for(let d of [...data,...val,...test])d.target=(d.y-mean)/sd;
let mid=train(model(0,r),first,12,seed+1000);
for(let noise of [0,1.5]){
let nr=rng(seed+811),second=data.slice(500).map(d=>({...d,target:d.target+noise*normal(nr)}));
let candidates={dense:train(clone(mid),second,12,seed+2000)};
for(let rank of [1,2,3,5])candidates["rank"+rank]=train(rewrite(mid,rng(seed+510),false,rank),second,12,seed+2000);
for(let k of [8,24])candidates["rank3_sparse"+k]=train(sparse(mid,rng(seed+510),k),second,12,seed+2000);
let direct=train(model(3,rng(seed+910)),first,12,seed+1000);direct=train(direct,second,12,seed+2000);
function choose(lambda){return Object.entries(candidates).reduce((a,b)=>valLoss(a[1],val)+lambda*cost(a[1])/500<=valLoss(b[1],val)+lambda*cost(b[1])/500?a:b);}
let models={...Object.fromEntries(Object.entries(candidates).map(([k,m])=>[k,[k,m]])),direct_rank3:["direct_rank3",direct],adaptive_cv:choose(0),adaptive_cost:choose(.5),adaptive_strong:choose(1.5)};
for(let [method,[selected,m]] of Object.entries(models)){let [p,s]=metric(m,test);rows.push({seed:seed+14,noise,method,selected,params:m.p.length,code_proxy:cost(m),val_mse:valLoss(m,val),test_mse:valLoss(m,test),pearson:p,spearman:s,n_val:val.length,n_test:test.length});}
}
}
return {rows,counts:{pbm:a.length,train:1000,first:500,second:500}};
}
const fs=require("fs");const r=experiment([fs.readFileSync(process.argv[2],"utf8")],Number(process.argv[3]||6));const keys=Object.keys(r.rows[0]);console.error(JSON.stringify(r.counts));console.log(keys.join("\t")+"\n"+r.rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
