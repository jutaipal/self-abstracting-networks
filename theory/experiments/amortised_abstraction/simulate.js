function experiment(){
 const J=8,L=3,lambda=1,alpha=.05,rep=3000,rows=[];
 let state=1729;function rng(){state=(Math.imul(state,1664525)+1013904223)>>>0;return (state+.5)/4294967296}
 function normal(){return Math.sqrt(-2*Math.log(rng()))*Math.cos(2*Math.PI*rng())}
 const masks=Array.from({length:256},(_,i)=>i),bits=masks.map(m=>Array.from({length:J},(_,i)=>i).filter(i=>(m>>i)&1)),ell=Math.log(256),a=Math.sqrt(1.5);
 for(let scenario of ["shared","subcritical","null"])for(let n of [100,400,1600,6400]){
  // Predictions are fixed from an external/discovery dictionary, not fitted to validation.
  // shared matches the candidate; subcritical has true per-context gain 1.25;
  // null makes every addition harmful.
  const theta=scenario==="shared"?a:scenario==="subcritical"?(1.25+a*a)/(2*a):0;
  let actual=bits.map(b=>b.length*(2*theta*a-a*a)-(b.length?lambda*(L+b.length):0));
  let best=Math.max(...actual),qBest=Math.max(...actual.filter((_,i)=>bits[i].length<=5));
  let methods={local5:{accept:0,false:0,gain:0,size:0},bundle_naive:{accept:0,false:0,gain:0,size:0},bundle_certified:{accept:0,false:0,gain:0,size:0},fixed_full_certified:{accept:0,false:0,gain:0,size:0}};
  for(let k=0;k<rep;k++){
   let obs=Array.from({length:J},()=>theta+normal()/Math.sqrt(n));
   let empirical=bits.map(b=>b.reduce((s,i)=>s+2*a*obs[i]-a*a,0)-(b.length?lambda*(L+b.length):0));
   let B=bits.map(b=>2*a*Math.sqrt(b.length/n)*Math.sqrt(2*(2*ell+Math.log(2/alpha))));
   let winner=(test,score)=>{let w=0;for(let i=1;i<256;i++)if(test(i)&&score(i)>score(w))w=i;return w};
   let selected={local5:winner(i=>bits[i].length<=5,i=>empirical[i]),bundle_naive:winner(()=>true,i=>empirical[i]),bundle_certified:winner(()=>true,i=>empirical[i]-B[i]),fixed_full_certified:empirical[255]>2*a*Math.sqrt(J/n)*Math.sqrt(2*Math.log(2/alpha))?255:0};
   for(let [name,i] of Object.entries(selected)){let t=methods[name];t.accept+=+(i!==0);t.false+=+(i!==0&&actual[i]<=0);t.gain+=actual[i];t.size+=bits[i].length}
  }
  rows.push({scenario,n,oracle_gain:best,local_oracle_gain:qBest,methods:Object.fromEntries(Object.entries(methods).map(([k,v])=>[k,Object.fromEntries(Object.entries(v).map(([a,b])=>[a,b/rep]))]))});
 }
 return {config:{J,L,lambda,alpha,rep,seed:1729},rows};
}
console.log(JSON.stringify(experiment(),null,2));
