const assert=require("node:assert/strict");const {detectFeatures,estimateContributions}=require("./shard_apriori_detector");
const x=Array.from({length:121},(_,i)=>(i-60)*.1),g=(x,c,w)=>Math.exp(-.5*((x-c)/w)**2);
const triple=x.map(v=>.1+g(v,0,1.15)+.28*g(v,1.15,.48)+.17*g(v,-1.05,.42)),single=x.map(v=>.1+g(v,0,1.15)),opts={standardError:.8/64,method:"shard"};
const catalogue=detectFeatures(triple,triple,opts);
assert.equal(catalogue.length,3);assert.equal(detectFeatures(single,single,opts).length,1);
const copy=JSON.stringify(catalogue),fit=estimateContributions(triple,catalogue);
assert.equal(fit.weights.length,3);assert.equal(JSON.stringify(catalogue),copy);
assert.throws(()=>detectFeatures([],[],opts));console.log("A priori shard detector smoke tests passed");
