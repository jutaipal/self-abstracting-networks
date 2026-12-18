function experiment(){
 const optimum=471/5120,trap=875/1024,eta=.05,steps=2000;
 let state=27831;function rng(){state=(Math.imul(state,1664525)+1013904223)>>>0;return(state+.5)/4294967296}
 function loss([a,b,c,d]){return ((a*c-1)**2+(b*d-1)**2)/2+((a*d-1)**2+(b*c-1)**2)/8+3*(a*a+b*b+c*c+d*d)/128}
 function grad([a,b,c,d]){return [(a*c-1)*c+(a*d-1)*d/4+3*a/64,(b*d-1)*d+(b*c-1)*c/4+3*b/64,(a*c-1)*a+(b*c-1)*b/4+3*c/64,(b*d-1)*b+(a*d-1)*a/4+3*d/64]}
 const prediction=([a,b,c,d])=>[a*c,a*d,b*c,b*d];
 function descend(x){let path=[];for(let i=0;i<=steps;i++){if([0,1,10,100,500,2000].includes(i))path.push({step:i,loss:loss(x),prediction:prediction(x)});if(i===steps)break;let g=grad(x);x=x.map((v,j)=>v-eta*g[j])}return {x,loss:loss(x),prediction:prediction(x),path}}
 const records=[];
 for(let i=0;i<100;i++){
  let start=[.75,-.75,.75,-.75].map(v=>v+(2*rng()-1)/64);
  let local=descend(start),continued=descend(local.x),f=local.x.map((v,j)=>j%2?-v:v),accept=loss(f)<local.loss,rewritten=descend(accept?f:local.x);
  records.push({mode:"trap_basin",i,start,local,continued,proposedLoss:loss(f),accept,rewritten})
 }
 for(let i=0;i<100;i++){let start=Array.from({length:4},()=>2*rng()-1);records.push({mode:"random_start",i,start,local:descend(start)})}
 records.push({mode:"positive_start",i:0,start:[.75,.75,.75,.75],local:descend([.75,.75,.75,.75])});
 // Check the global certificate numerically on all starts and end points.
 function certificate([a,b,c,d]){let p=77/80;return ((a*c-p)**2+(b*d-p)**2)/2+((a*d-p)**2+(b*c-p)**2)/8+3*((a-c)**2+(b-d)**2)/160+3*((a-d)**2+(b-c)**2)/640}
 let maxCertificateError=Math.max(...records.flatMap(z=>[z.start,z.local.x,...(z.rewritten?[z.rewritten.x]:[])]).map(x=>Math.abs(loss(x)-optimum-certificate(x))));
 const summarize=values=>({n:values.length,global:values.filter(x=>Math.abs(x.loss-optimum)<1e-7).length,trap:values.filter(x=>Math.abs(x.loss-trap)<1e-7).length,wrongSign:values.filter(x=>x.prediction.some(v=>v<0)).length,min:Math.min(...values.map(x=>x.loss)),mean:values.reduce((s,x)=>s+x.loss,0)/values.length,max:Math.max(...values.map(x=>x.loss))});
 return {config:{eta,steps,seed:27831,optimum,trap},maxCertificateError,summary:{trapLocal:summarize(records.filter(x=>x.mode==="trap_basin").map(x=>x.local)),trapContinued:summarize(records.filter(x=>x.mode==="trap_basin").map(x=>x.continued)),trapRewrite:summarize(records.filter(x=>x.mode==="trap_basin").map(x=>x.rewritten)),random:summarize(records.filter(x=>x.mode==="random_start").map(x=>x.local)),positive:summarize(records.filter(x=>x.mode==="positive_start").map(x=>x.local))},records}
}
console.log(JSON.stringify(experiment(),null,2));
