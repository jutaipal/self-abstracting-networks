function experiment(){
 let state=26017;function rand(){state=(Math.imul(state,1664525)+1013904223)>>>0;return (state+.5)/4294967296}
 function normal(){return Math.sqrt(-2*Math.log(rand()))*Math.cos(2*Math.PI*rand())}
 let lambda=1,cost=4,J=12;
 const point=(angle,len)=>[len*Math.cos(angle),len*Math.sin(angle)];
 const dot=(a,b)=>a[0]*b[0]+a[1]*b[1];
 function spectral(a,b,c){let d=Math.hypot(a-c,2*b),s=(a+c+d)/2,angle=.5*Math.atan2(2*b,a-c);return {s,E:a+c,u:point(angle,1)}}
 function gram(xs,ids){let a=0,b=0,c=0;for(let i of ids){let x=xs[i];a+=x[0]**2;b+=x[0]*x[1];c+=x[1]**2}return spectral(a,b,c)}
 function active(xs,u){return xs.map((x,i)=>i).filter(i=>dot(xs[i],u)**2>lambda)}
 function F(xs,u){return xs.reduce((s,x)=>s+Math.max(0,dot(x,u)**2-lambda),0)}
 function oracle(xs){let best={F:0,s:0,E:0,A:[],u:[1,0]};for(let mask=1;mask<2**xs.length;mask++){let A=[];for(let j=0;j<xs.length;j++)if(mask&(1<<j))A.push(j);let sp=gram(xs,A),f=sp.s-lambda*A.length;if(f>best.F)best={...sp,F:f,A}}return best}
 function refine(xs,u){let f=F(xs,u);for(let t=0;t<8;t++){let A=active(xs,u);if(!A.length)break;let v=gram(xs,A).u,g=F(xs,v);if(g<=f+1e-10)break;u=v;f=g}return {u,F:f}}
 function trial(xs,scenario,seed){let o=oracle(xs),anchors=xs.filter(x=>dot(x,x)>0).map(x=>point(Math.atan2(x[1],x[0]),1));let a=anchors.map(u=>({u,F:F(xs,u)})).sort((x,y)=>y.F-x.F)[0],p=gram(xs,xs.map((_,i)=>i)).u;
 let f=refine(xs,a.u),multi=anchors.map(u=>refine(xs,u)).sort((x,y)=>y.F-x.F)[0],gap=o.E?o.s*(1-o.s/o.E):0;
 if(a.F+1e-8<o.F-gap||a.F>o.F+1e-8||f.F+1e-8<a.F||multi.F>o.F+1e-8)throw Error("bound failed");
 let models={anchor:a.F,refined:f.F,multistart:multi.F,global_spectral:F(xs,p),oracle:o.F};
 let out={};for(let [k,v] of Object.entries(models))out[k]={F:v,gain:Math.max(0,v-cost),fraction:o.F>0?v/o.F:null};
 return {scenario,seed,purity:o.E?o.s/o.E:null,boundGap:gap,actualGap:o.F-a.F,oracleSize:o.A.length,models:out,xs};
 }
 let rows=[];
 for(let scenario of ["coherent","overlapping","diffuse","no_gain"])for(let seed=0;seed<80;seed++){
  let angle=rand()*Math.PI, xs=[];
  for(let j=0;j<J;j++){
   let th,len;
   if(scenario==="coherent"){th=angle+(j<8?0:Math.PI/2)+.09*normal();len=Math.sqrt(j<8?1.65+.25*rand():1.3+.5*rand())}
   else if(scenario==="overlapping"){th=angle+(j<5?0:j<10?Math.PI/2:Math.PI/4)+.16*normal();len=Math.sqrt(1.6+1.1*rand())}
   else if(scenario==="diffuse"){th=angle+Math.PI*rand();len=Math.sqrt(1.0+1.8*rand())}
   else{th=angle+Math.PI*rand();len=Math.sqrt(.1+.85*rand())}
   xs.push(point(th,len));
  }
  rows.push(trial(xs,scenario,seed));
 }
 let counterexample=trial(Array.from({length:6},(_,i)=>point((i<3?-1:1)*Math.PI/9,Math.sqrt(2))),"anchor_misses",0);
 return {config:{J,lambda,cost,seed:26017,n:80,dimension:2},rows,counterexample};
}
console.log(JSON.stringify(experiment(),null,2));
