const assert=require("node:assert/strict");const {detectGeometryFeatures}=require("./shard_geometry_detector");
const X=Array.from({length:121},(_,i)=>(i-60)*.1),g=(x,c,w)=>Math.exp(-.5*((x-c)/w)**2),opts={standardError:.8/64};
const single=X.map(x=>.1+g(x,0,1.15)),weak=X.map(x=>.1+g(x,0,1.15)+.06*g(x,1.15,.48)),triple=X.map(x=>.1+g(x,0,1.15)+.28*g(x,1.15,.48)+.17*g(x,-1.05,.42));
assert.equal(detectGeometryFeatures(single,single,opts).length,1);assert.equal(detectGeometryFeatures(weak,weak,opts).length,2);assert.equal(detectGeometryFeatures(triple,triple,opts).length,3);assert.throws(()=>detectGeometryFeatures([],[],opts));console.log("Geometry detector smoke tests passed");
