// Reusable one-dimensional shoulder shard detector; dependency-free CommonJS.
// Inputs: two independent mean profiles sampled on x=-5..5 (61 equally spaced bins),
// normalized coordinate units, known standard error per bin of confirmation mean.
// For real counts use an independently calibrated heteroscedastic covariance model instead.
function detectShoulder(discovery,confirmation,{standardError,mode="shape_control",z=2.326}={}){
 const X=Float64Array.from({length:61},(_,i)=>(i-30)/6),L=X.length;
 if(discovery.length!==L||confirmation.length!==L||!Array.from(discovery).every(Number.isFinite)||!Array.from(confirmation).every(Number.isFinite))throw Error("Expected two finite 61-bin mean profiles");
 if(!(standardError>0)||!Number.isFinite(standardError)||!(z>0)||!Number.isFinite(z))throw Error("Specify positive finite confirmation standardError and z");
 if(!["peak","residual_peak","residual_scan","conditional","conditional_multi","shape_control"].includes(mode))throw Error("Unknown mode");
 const y=Float64Array.from(discovery),v=Float64Array.from(confirmation);
 function dot(a,b){let s=0;for(let i=0;i<L;i++)s+=a[i]*b[i];return s}
 const norm=a=>Math.sqrt(dot(a,a)),sub=(a,b)=>a.map((v,i)=>v-b[i]),scale=(a,c)=>a.map(v=>v*c);
 const gauss=(c,w)=>X.map(x=>Math.exp(-.5*((x-c)/w)**2));
 const templates=[];
 for(let c=-4;c<=4.001;c+=.125)for(let w of [.35,.5,.7,.9,1.15,1.4,1.7]){let h=gauss(c,w);templates.push({c,w,h})}
 function centered(h){let m=h.reduce((s,v)=>s+v,0)/L;return h.map(v=>v-m)}
 for(let t of templates){t.hc=centered(t.h);t.nn=dot(t.hc,t.hc)}
 function bestOne(y,allowed=()=>true){let yc=centered(y),best=null,score=-Infinity;
 for(let t of templates){if(!allowed(t))continue;let a=Math.max(0,dot(t.hc,yc)/t.nn),s=a*a*t.nn;if(s>score){score=s;best={c:t.c,w:t.w,a}}}
 return best}
 function fit(y,atoms){let yc=centered(y),hs=atoms.map(a=>gauss(a.c,a.w)),h=hs.map(centered),a=h.map(v=>Math.max(0,dot(v,yc)/dot(v,v)));
 if(a.length===2){let u=dot(h[0],h[0]),v=dot(h[1],h[1]),k=dot(h[0],h[1]),b=dot(h[0],yc),c=dot(h[1],yc),det=u*v-k*k;if(det>1e-10){a=[(b*v-c*k)/det,(c*u-b*k)/det]}if(a[0]<0)a=[0,Math.max(0,c/v)];if(a[1]<0)a=[Math.max(0,b/u),0];}
 let p=y.map((_,i)=>a.reduce((s,v,j)=>s+v*hs[j][i],0)),b=y.reduce((s,v,i)=>s+v-p[i],0)/L;p=p.map(v=>v+b);
 return {atoms:atoms.map((t,i)=>({...t,a:a[i]})),p,sse:dot(sub(y,p),sub(y,p))}}
 function refine(y,m){for(let step of [.125,.0625,.03125,.015625])for(let sweep=0;sweep<2;sweep++)for(let j=0;j<m.atoms.length;j++)for(let k of ["c","w"]){let best=m;for(let d of [-step,step]){let aa=m.atoms.map(a=>({...a}));aa[j][k]+=d;if(aa[j].w<.25||aa[j].w>2.2||Math.abs(aa[j].c)>4.5)continue;let q=fit(y,aa);if(q.sse<best.sse)best=q}m=best}return m}
 function project(h,b){let v=centered(h);for(let u of b){let a=dot(v,u);v=v.map((x,i)=>x-a*u[i])}return v}
 function basis(m){let t=m.atoms[0],h=gauss(t.c,t.w),b=[];for(let v of [h,h.map((v,i)=>v*(X[i]-t.c)/(t.w*t.w)),h.map((v,i)=>v*(X[i]-t.c)**2/(t.w**3))]){let q=project(v,b),n=norm(q);if(n>1e-8)b.push(scale(q,1/n))}return b}
 function smooth(y){return y.map((_,i)=>{let s=0,w=0;for(let j=Math.max(0,i-5);j<=Math.min(L-1,i+5);j++){let k=Math.exp(-.5*((i-j)/2)**2);s+=k*y[j];w+=k}return s/w})}
 function peaks(y){let q=smooth(y),cs=[];for(let i=1;i<L-1;i++)if(q[i]>q[i-1]&&q[i]>=q[i+1])cs.push(X[i]);return cs}
 function propose(y,parent,mode){let r=sub(y,parent.p),b=basis(parent),ps=mode==="peak"?peaks(y):mode==="residual_peak"?peaks(r):[],best=null,score=-Infinity,ranked=[];
 for(let t of templates){if(Math.abs(t.c-parent.atoms[0].c)<.4)continue;if(mode.endsWith("peak")&&!ps.some(c=>Math.abs(c-t.c)<=.17))continue;
 let h=mode.startsWith("conditional")?project(t.h,b):t.hc,n=norm(h);if(n<.08)continue;let s=dot(h,r)/n;ranked.push({t,s});if(s>score){best=t;score=s}}
 if(!best||score<=0)return parent;
 let q=refine(y,fit(y,[parent.atoms[0],{c:best.c,w:best.w}]));if(mode==="conditional_multi"){let used=[best.c];for(let z of ranked.sort((a,b)=>b.s-a.s)){if(used.some(c=>Math.abs(c-z.t.c)<.35))continue;used.push(z.t.c);let alt=refine(y,fit(y,[parent.atoms[0],{c:z.t.c,w:z.t.w}]));if(alt.sse<q.sse)q=alt;if(used.length>=4)break}}return q;
 }
 function fitAsym(y,atom){
let h=X.map(x=>Math.exp(-.5*((x-atom.c)/(x<atom.c?atom.wl:atom.wr))**2)),hc=centered(h),yc=centered(y),a=Math.max(0,dot(hc,yc)/dot(hc,hc)),b=y.reduce((s,v,i)=>s+v-a*h[i],0)/L,p=h.map(v=>a*v+b);return {atom:{...atom,a},p,sse:dot(sub(y,p),sub(y,p))};
}
function asym(y,parent){let t=parent.atoms[0],m=fitAsym(y,{c:t.c,wl:t.w,wr:t.w});for(let step of [.125,.0625,.03125,.015625])for(let sweep=0;sweep<3;sweep++)for(let k of ["c","wl","wr"]){let best=m;for(let s of [-step,step]){let a={...m.atom};a[k]+=s;if(a.wl<.25||a.wr<.25||a.wl>2.2||a.wr>2.2)continue;let q=fitAsym(y,a);if(q.sse<best.sse)best=q}m=best}return m;}

 const parent=refine(y,fit(y,[bestOne(y)])),p0=mode==="shape_control"?asym(y,parent):parent,q=propose(y,parent,mode==="shape_control"?"conditional_multi":mode);
 const d=sub(q.p,p0.p),gain=dot(sub(v,p0.p),sub(v,p0.p))-dot(sub(v,q.p),sub(v,q.p)),se=2*standardError*norm(d);
 const accepted=q.atoms.length===2&&q.atoms.every(t=>t.a>.005)&&se>0&&gain>z*se;
 return {accepted,mode,gain,standardError:se,zScore:se>0?gain/se:0,parent:p0,proposal:q,model:accepted?q:p0};
}
module.exports={detectShoulder};
