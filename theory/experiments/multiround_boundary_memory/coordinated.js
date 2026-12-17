// Multiround sequence boundary revision and representation memory.
function experiment(){
 const V=64,rounds=5,nd=3,nc=12,sigma=2,margin=.65,alpha=.05/40; // 20 possible sequential decisions per trajectory
 const words=Array.from({length:V},(_,i)=>i.toString(2).padStart(6,"0").replaceAll("0","A").replaceAll("1","C"));
 const mean=x=>x.reduce((s,v)=>s+v,0)/x.length;
 function rng(seed){return ()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296}}
 function normal(r){return Math.sqrt(-2*Math.log(Math.max(r(),1e-12)))*Math.cos(2*Math.PI*r())}
 function tail(z){let t=1/(1+.2316419*Math.abs(z)),p=Math.exp(-z*z/2)/Math.sqrt(2*Math.PI)*t*(.31938153+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return z>=0?p:1-p}
 let all=Array.from({length:V},(_,i)=>i),initial=[all];
 const key=p=>p.map(g=>g.slice().sort((a,b)=>a-b).join(",")).sort().join("|");
 function pred(p,y){let v=Array(V).fill(0);for(let g of p){let m=mean(g.map(i=>y[i]));for(let i of g)v[i]=m}return v}
 function mse(p,y){return mean(p.map((v,i)=>(v-y[i])**2))}
 function loss(p,y){return mse(pred(p,y),y)}
 function candidates(p,mem,maxLeaves=8){let result=new Map();const add=(q,type,groups)=>{if(q.length>maxLeaves||key(q)===key(p))return;let k=key(q);if(!result.has(k))result.set(k,{q,type,groups})};
 for(let a=0;a<p.length;a++){let g=p[a];for(let j=0;j<6;j++){let l=g.filter(i=>words[i][j]==="A"),h=g.filter(i=>words[i][j]==="C");if(l.length&&h.length)add(p.filter((_,k)=>k!==a).concat([l,h]),"split",[l,h])}}
 for(let a=0;a<p.length;a++)for(let b=a+1;b<p.length;b++)add(p.filter((_,i)=>i!==a&&i!==b).concat([p[a].concat(p[b])]),"merge",[p[a],p[b]]);
 for(let q of mem)add(q,"recall",null);
 return [...result.values()]}
 function avg(old,x,nold,nnew){return x.map((v,i)=>(nold*old[i]+nnew*v)/(nold+nnew))}
 function rule(bits,ctx){let [a,b,c,d]=bits;return all.map(i=>{let base=words[i][a]==="C",exc=words[i][b]==="C"&&words[i][c]==="C",ext=words[i][b]==="A"&&words[i][d]==="C";if(ctx===0||ctx===3)return base?1.6:0;if(ctx===1)return base?(exc?-1.6:1.6):ext?1.6:0;return base?(words[i][b]==="C"?-1.6:1.6):0})}
 function splitData(r,t,n){return t.map(v=>v+sigma/Math.sqrt(n)*normal(r))}
 function accept(prop,p,D,C){if(prop.type==="merge"){let [a,b]=prop.groups,d=mean(a.map(i=>C[i]))-mean(b.map(i=>C[i])),se=sigma/Math.sqrt(nc)*Math.sqrt(1/a.length+1/b.length);return Math.max(tail((d+margin)/se),tail((margin-d)/se))<alpha}
 let old=pred(p,D),next=pred(prop.q,D),diff=next.map((v,i)=>v-old[i]),gain=mean(old.map((v,i)=>v*v-next[i]*next[i]+2*C[i]*diff[i])),se=2*sigma/Math.sqrt(nc)*Math.sqrt(diff.reduce((a,v)=>a+v*v,0))/V;
 return se>0&&(tail(gain/se)<alpha||(prop.q.length<p.length&&tail((gain+.08)/se)<alpha))}
 function trial(seed){
 let r=rng(seed),order=[0,1,2,3,4,5];for(let i=5;i>0;i--){let j=Math.floor(r()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
 let truth=Array.from({length:4},(_,i)=>rule(order,i)),data=truth.map(t=>Array.from({length:rounds},()=>({D:splitData(r,t,nd),C:splitData(r,t,nc)}))),methods=["coordinated_memory","coordinated_no_memory","local_memory","restart","tree_refit","ridge"],out=[];
 for(let method of methods){let p=initial,mem=[],frozen=null;
 for(let ctx=0;ctx<4;ctx++){if(method==="restart")p=initial;if(method==="frozen"&&frozen)p=frozen;let Dsum=Array(V).fill(0),F=Array(V).fill(0),dn=0,fn=0;
 for(let k=0;k<rounds;k++){let {D,C}=data[ctx][k];Dsum=avg(Dsum,D,dn,nd);dn+=nd;let prevF=F,prevN=fn;let proposal=null,accepted=false;let ridgePred=null;
 if(method==="tree_refit"){ // conventional grow/prune greedy using all preceding observations plus current D, BIC penalty
 let T=avg(prevF,D,prevN,nd),n=prevN+nd,pen=sigma*sigma*Math.log(V*n)/(V*n);p=initial;
 for(let j=0;j<8;j++){let cur=loss(p,T)+pen*p.length,opts=candidates(p,[]).filter(v=>v.type==="split").sort((a,b)=>loss(a.q,T)+pen*a.q.length-loss(b.q,T)-pen*b.q.length);if(!opts.length||loss(opts[0].q,T)+pen*opts[0].q.length>=cur)break;p=opts[0].q}
 }else if(method==="ridge"||method==="cell_shrink"){
 // Ridge on complete binary Walsh basis (main effects and interactions of every order).
 // Degree-specific penalty; selected from the same current independent C for prediction, not inference.
 let T=avg(prevF,D,prevN,nd),coeff=all.map(mask=>mean(T.map((v,i)=>{let x=mask&i,sgn=1;while(x){sgn=-sgn;x&=x-1}return v*sgn})));
 let degree=all.map(i=>i.toString(2).replaceAll("0","").length);
 let basis=all.map(i=>all.map(mask=>{let x=mask&i,sgn=1;while(x){sgn=-sgn;x&=x-1}return sgn}));
 let opts=method==="ridge"?[0,.01,.03,.1,.3,1,3,10,30]:[0,.05,.1,.25,.5,.75,1];
 let make=(a,co)=>all.map(i=>basis[i].reduce((s,z,m)=>s+z*co[m]*(m===0?1:method==="ridge"?1/(1+a*degree[m]**3):a),0));
 let best=opts.map(a=>[a,mse(make(a,coeff),C)]).sort((a,b)=>a[1]-b[1])[0][0];
 let R=avg(T,C,prevN+nd,nc),co=all.map(mask=>mean(R.map((v,i)=>basis[i][mask]*v)));ridgePred=make(best,co);
 }else if(method!=="frozen"||!frozen){
 let T=avg(prevF,D,prevN,nd),n=prevN+nd,pen=sigma*sigma*Math.log(V*n)/(V*n);
 let opts=candidates(p,method.endsWith("_memory")&&!method.endsWith("no_memory")?mem:[]);
 if(method.startsWith("coordinated")){
 let q=initial;
 for(let j=0;j<7;j++){let cs=candidates(q,[]).filter(v=>v.type==="split").sort((a,b)=>loss(a.q,T)+pen*a.q.length-loss(b.q,T)-pen*b.q.length);
 if(!cs.length||loss(cs[0].q,T)+pen*cs[0].q.length>=loss(q,T)+pen*q.length)break;q=cs[0].q}
 if(key(q)!==key(p)&&!opts.some(z=>key(z.q)===key(q)))opts.push({q,type:"rebuild",groups:null});
 }
 opts.sort((a,b)=>loss(a.q,T)+pen*a.q.length-loss(b.q,T)-pen*b.q.length);
 if(opts.length&&loss(opts[0].q,T)+pen*opts[0].q.length<loss(p,T)+pen*p.length){proposal=opts[0];accepted=accept(proposal,p,T,C);if(accepted)p=proposal.q}
 }
 F=avg(avg(F,D,fn,nd),C,fn+nd,nc);fn+=nd+nc;
 let prediction=ridgePred??pred(p,F);
 out.push({seed,method,ctx,round:k+1,risk:mse(prediction,truth[ctx]),leaves:ridgePred?null:p.length,proposal:proposal?.type??null,accepted,partition:ridgePred?null:key(p),truth:truth[ctx],bits:order.slice(0,4)});
 }
 if(method.endsWith("_memory")&&!method.endsWith("no_memory")&&!mem.some(q=>key(q)===key(p)))mem.push(p);
 if(method==="frozen"&&ctx===0)frozen=p;
 }
 }
 return out;
 }
 let runs=[];for(let seed=20201;seed<=20240;seed++)runs.push(...trial(seed));
 return {config:{V,rounds,nd,nc,sigma,margin,alpha,seedStart:20201,seedEnd:20240},runs};
}
console.log(JSON.stringify(experiment(),null,2));
