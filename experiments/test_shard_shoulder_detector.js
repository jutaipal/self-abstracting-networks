const assert=require("node:assert/strict");const {detectShoulder}=require("../experiments/shard_shoulder_detector");
const x=Array.from({length:61},(_,i)=>(i-30)/6),g=(x,c,w)=>Math.exp(-.5*((x-c)/w)**2);
const pure=x.map(v=>.1+g(v,0,1.15)),shoulder=x.map(v=>.1+g(v,0,1.15)+.28*g(v,1.15,.48)),asym=x.map(v=>.1+g(v,0,v<0?1.15*.82:1.15*1.18));
const opts={standardError:.8/Math.sqrt(2048)};
assert.equal(detectShoulder(shoulder,shoulder,opts).accepted,true);
assert.equal(detectShoulder(pure,pure,opts).accepted,false);
assert.equal(detectShoulder(asym,asym,opts).accepted,false);
assert.throws(()=>detectShoulder([],[],opts));
console.log("Shoulder detector deterministic smoke tests passed");
