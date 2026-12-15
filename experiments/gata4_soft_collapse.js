// Node.js, no dependencies. Arguments: PBM TSV, SELEX TSV, seeds.
function experiment(raw,seeds=6){
const C=8,K=6,D=4*K,R=3,NT=12;
function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s};
const rc=s=>s.split("").reverse().map(c=>"TGCA"["ACGT".indexOf(c)]).join("");
const key=s=>s<rc(s)?s:rc(s);
const parse=s=>{let m=new Map();for(let l of s.trim().split("\n").slice(1)){let [seq,v]=l.split("\t"),y=+v;if(!/^[ACGT]{10}$/.test(seq)||!Number.isFinite(y))continue;let k=key(seq);if(!m.has(k))m.set(k,[]);m.get(k).push(y)}return [...m].map(([seq,a])=>({seq,x:Uint8Array.from(seq,c=>"ACGT".indexOf(c)),y:a.reduce((s,v)=>s+v,0)/a.length}))};
const a=parse(raw[0]),b=parse(raw[1]),aset=new Set(a.map(x=>x.seq)),external=b.filter(x=>!aset.has(x.seq));
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function correlation(a,b){let n=a.length,am=a.reduce((s,v)=>s+v,0)/n,bm=b.reduce((s,v)=>s+v,0)/n,x=0,y=0,z=0;for(let i=0;i<n;i++){let p=a[i]-am,q=b[i]-bm;x+=p*q;y+=p*p;z+=q*q}return x/Math.sqrt(y*z)}
function ranks(a){let ix=a.map((_,i)=>i).sort((i,j)=>a[i]-a[j]),r=Array(a.length);for(let i=0;i<ix.length;){let j=i+1;while(j<ix.length&&a[ix[j]]===a[ix[i]])j++;for(let k=i;k<j;k++)r[ix[k]]=(i+j-1)/2;i=j}return r}
function model(rank,r){let n=rank?C*rank+rank*D:C*D;let p=new Float64Array(n+C+C+1);for(let i=0;i<n;i++)p[i]=normal(r)*(rank?.18:.12);for(let i=n+C;i<n+2*C;i++)p[i]=normal(r)*.12;return {rank,n,p}}
function weights(m){if(!m.rank)return m.p.subarray(0,C*D);let w=new Float64Array(C*D),r=m.rank;for(let c=0;c<C;c++)for(let j=0;j<D;j++){for(let k=0;k<r;k++)w[c*D+j]+=m.p[c*r+k]*m.p[C*r+k*D+j];if(m.residual)w[c*D+j]+=m.p[C*r+r*D+c*D+j]}return w}
function forward(m,w,x,grad,dy){let p=m.p,n=m.n,out=p[n+2*C],h=new Float64Array(C),pos=new Int8Array(C),rev=new Int8Array(C);
for(let c=0;c<C;c++){let best=0,bi=-1,br=0;for(let s=0;s<=10-K;s++)for(let f=0;f<2;f++){let v=p[n+c];for(let j=0;j<K;j++)v+=w[c*D+j*4+(f?3-x[9-s-j]:x[s+j])];if(v>best){best=v;bi=s;br=f}}h[c]=best;pos[c]=bi;rev[c]=br;out+=best*p[n+C+c]}
if(grad){let e=out-dy;grad.p[n+2*C]+=e;for(let c=0;c<C;c++){grad.p[n+C+c]+=e*h[c];if(pos[c]<0)continue;let d=e*p[n+C+c];grad.p[n+c]+=d;for(let j=0;j<K;j++)grad.w[c*D+j*4+(rev[c]?3-x[9-pos[c]-j]:x[pos[c]+j])]+=d}}
return out}
function train(m,data,epochs,seed,anneal=false){let rng2=rng(seed),p=m.p,ma=new Float64Array(p.length),va=new Float64Array(p.length),t=0;for(let e=0;e<epochs;e++){let list=shuffle(data,rng2);for(let off=0;off<list.length;off+=32){let g={p:new Float64Array(p.length),w:new Float64Array(C*D)},w=weights(m),end=Math.min(off+32,list.length);for(let i=off;i<end;i++)forward(m,w,list[i].x,g,list[i].target);
if(m.rank){let r=m.rank;for(let c=0;c<C;c++)for(let k=0;k<r;k++)for(let j=0;j<D;j++){let v=g.w[c*D+j];g.p[c*r+k]+=v*p[C*r+k*D+j];g.p[C*r+k*D+j]+=v*p[c*r+k]}if(m.residual)g.p.set(g.w,C*r+r*D);}else g.p.set(g.w);
t++;for(let i=0;i<p.length;i++){let v=g.p[i]/(end-off)+.001*p[i];ma[i]=.9*ma[i]+.1*v;va[i]=.999*va[i]+.001*v*v;p[i]-=.008*(ma[i]/(1-.9**t))/(Math.sqrt(va[i]/(1-.999**t))+1e-8)}
if(m.residual&&anneal){let a=C*m.rank+m.rank*D,scale=Math.max(0,1-(e+1)/epochs)/Math.max(1e-12,1-e/epochs);if(end===list.length){for(let i=a;i<m.n;i++)p[i]*=scale;}}
}}return m}
function clone(m){return {...m,p:m.p.slice()}}
function norm(v){let d=Math.sqrt(dot(v,v))||1;return v.map(x=>x/d)}
function canonical(m){
let q=clone(m);if(q.rank)throw Error("canonical expects dense");
for(let c=0;c<C;c++)for(let j=0;j<K;j++){let off=c*D+j*4,avg=0;for(let b=0;b<4;b++)avg+=q.p[off+b]/4;for(let b=0;b<4;b++)q.p[off+b]-=avg;q.p[q.n+c]+=avg;}return q;
}
function rewrite(m,r,random){let w=weights(m),vs=[];for(let k=0;k<R;k++){let v=Float64Array.from({length:D},()=>normal(r));for(let it=0;it<(random?1:40);it++){if(!random){let a=Float64Array.from({length:C},(_,c)=>dot(w.subarray(c*D,c*D+D),v));v=Float64Array.from({length:D},(_,j)=>a.reduce((s,x,c)=>s+x*w[c*D+j],0))}for(let u of vs){let d=dot(v,u);for(let j=0;j<D;j++)v[j]-=d*u[j]}v=norm(v)}vs.push(v)}
let q=model(R,r);for(let k=0;k<R;k++){q.p.set(vs[k],C*R+k*D);for(let c=0;c<C;c++)q.p[c*R+k]=dot(w.subarray(c*D,c*D+D),vs[k])}q.p.set(m.p.subarray(m.n),q.n);return q}
function expand(m,r,random=false){
let q=rewrite(m,r,random),w=weights(m),w0=weights(q),n=q.n+C*D,p=new Float64Array(n+C+C+1);
p.set(q.p.subarray(0,q.n));for(let i=0;i<C*D;i++)p[q.n+i]=w[i]-w0[i];p.set(q.p.subarray(q.n),n);return {rank:R,n,p,residual:true};
}
function collapse(m){let n=C*R+R*D,p=new Float64Array(n+C+C+1);p.set(m.p.subarray(0,n));p.set(m.p.subarray(m.n),n);return {rank:R,n,p};}
function metric(m,data){let w=weights(m),p=data.map(d=>forward(m,w,d.x)),y=data.map(d=>d.y);return [correlation(p,y),correlation(ranks(p),ranks(y))]}
function valLoss(m,data){let w=weights(m);return data.reduce((s,d)=>s+(forward(m,w,d.x)-d.target)**2,0)/data.length}
function ridge(train,val){const dim=1+40+144;function features(x){let z=[0];for(let i=0;i<10;i++)z.push(1+4*i+x[i]);for(let i=0;i<9;i++)z.push(41+16*i+4*x[i]+x[i+1]);return z}
let data=train.map(d=>({f:features(d.x),target:d.target}));let best=null,loss=Infinity;for(let lambda of [.001,.01,.1]){let p=new Float64Array(dim);for(let e=0;e<50;e++)for(let d of data){let err=d.f.reduce((s,i)=>s+p[i],0)-d.target;for(let i of d.f)p[i]-=.008*(err+lambda*p[i])}let f=x=>features(x).reduce((s,i)=>s+p[i],0);let v=val.reduce((s,d)=>s+(f(d.x)-d.target)**2,0)/val.length;if(v<loss){loss=v;best={f,lambda}}}return best}
let rows=[];
for(let seed=0;seed<seeds;seed++){let r=rng(173+(seed+8)*100),group=s=>{let k=s.slice(3,7),rev=rc(k);return k<rev?k:rev},groups=shuffle([...new Set(a.map(d=>group(d.seq)))],r),gtrain=new Set(groups.slice(0,Math.floor(groups.length*.65))),gval=new Set(groups.slice(Math.floor(groups.length*.65),Math.floor(groups.length*.8))),train=shuffle(a.filter(d=>gtrain.has(group(d.seq))),r).slice(0,1000),val=shuffle(a.filter(d=>gval.has(group(d.seq))),r).slice(0,350),test=a.filter(d=>!gtrain.has(group(d.seq))&&!gval.has(group(d.seq))),ext=external;
if(train.length<1000||val.length<100||test.length<100)throw Error("insufficient groups");
let initial=train.slice(0,500),mean=initial.reduce((s,d)=>s+d.y,0)/initial.length,sd=Math.sqrt(initial.reduce((s,d)=>s+(d.y-mean)**2,0)/initial.length);for(let d of [...train,...val])d.target=(d.y-mean)/sd;
let dense0=model(0,r),first=train.slice(0,500),second=train.slice(500);let mid=trainFn(dense0,first,12,seed+1000);
function trainFn(m,data,e,s){return trainNetwork(m,data,e,s)}
// trainNetwork alias set outside loop to avoid training array shadowing.
let cm=canonical(mid),gauge_error=Math.max(...val.map(d=>Math.abs(forward(mid,weights(mid),d.x)-forward(cm,weights(cm),d.x))));
let dense=trainFn(clone(mid),second,12,seed+2000);
let compact=trainFn(rewrite(mid,rng(seed+510),false),second,12,seed+2000);
let gauge=trainFn(rewrite(cm,rng(seed+510),false),second,12,seed+2000);
let random=trainFn(rewrite(cm,rng(seed+510),true),second,12,seed+2000);
let direct=trainFn(model(R,r),first,12,seed+1000);direct=trainFn(direct,second,12,seed+2000);
let replay=trainFn(rewrite(cm,rng(seed+510),false),train,6,seed+2000);
let dense_replay=trainFn(clone(mid),train,6,seed+2000);
let post=rewrite(dense,r,false);
let ex=expand(cm,rng(seed+510)),exact_error=Math.max(...val.map(d=>Math.abs(forward(cm,weights(cm),d.x)-forward(ex,weights(ex),d.x))));
let soft=collapse(trainNetwork(ex,second,12,seed+2000,true));
let rex=expand(cm,rng(seed+510),true),random_soft=collapse(trainNetwork(rex,second,12,seed+2000,true));
for(let [method,m] of Object.entries({dense,direct,structural:compact,gauge_structural:gauge,random_rewrite:random,posthoc:post,gauge_replay:replay,dense_replay,soft_collapse:soft,random_soft})){let [p,s]=metric(m,test),[q,t]=metric(m,ext);rows.push({seed:seed+8,method,params:m.p.length,gauge_error,exact_error,n_val:val.length,n_test:test.length,val_mse:valLoss(m,val),pbm_pearson:p,pbm_spearman:s,selex_pearson:q,selex_spearman:t})}
let rr=ridge(train,val);function rmetric(data){let p=data.map(d=>rr.f(d.x)),y=data.map(d=>d.y);return [correlation(p,y),correlation(ranks(p),ranks(y))]}let [p,s]=rmetric(test),[q,t]=rmetric(ext);rows.push({seed:seed+8,method:"positional_ridge",params:185,gauge_error,exact_error,n_val:val.length,n_test:test.length,val_mse:val.reduce((s,d)=>s+(rr.f(d.x)-d.target)**2,0)/val.length,pbm_pearson:p,pbm_spearman:s,selex_pearson:q,selex_spearman:t});
}
return {rows,counts:{pbm:a.length,selex:b.length,external:external.length,train:1000,val:350,test:a.length-1350}};
function trainNetwork(m,data,e,s,anneal=false){return train(m,data,e,s,anneal)}
}
const fs=require("fs");const r=experiment(process.argv.slice(2,4).map(p=>fs.readFileSync(p,"utf8")),Number(process.argv[4]||6));const keys=Object.keys(r.rows[0]);console.error(JSON.stringify(r.counts));console.log(keys.join("\t")+"\n"+r.rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
