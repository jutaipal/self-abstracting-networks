// Node.js; synthetic overlapping Gaussian profiles, independent confirmation.
function experiment(seeds=32){
 const X=Float64Array.from({length:61},(_,i)=>(i-30)/6),L=X.length,noise=.8;
 function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
 const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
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
let rows=[];
 for(let seed=0;seed<seeds;seed++)for(let task of ["null","shoulder","weak","asymmetry"]){
 let r=rng(881+(seed+48)*137),c=(r()-.5)*.4,w=1.15+(r()-.5)*.24,sgn=r()<.5?-1:1,dist=task==="resolved"?2.9:1.15,minorC=c+sgn*dist,minorW=.48+(r()-.5)*.12,amp=task==="shoulder"?.28:task==="weak"?.12:task==="resolved"?.35:0;
 let h=gauss(c,w),h2=gauss(minorC,minorW),truth=X.map((x,i)=>.1+(task==="asymmetry"?Math.exp(-.5*((x-c)/(x<c?w*.82:w*1.18))**2):h[i])+amp*h2[i]);
 let actualPeaks=0;for(let i=1;i<L-1;i++)if(truth[i]>truth[i-1]&&truth[i]>=truth[i+1])actualPeaks++;
 let a=new Float64Array(L),b=new Float64Array(L);
 for(let n=1;n<=2048;n++){for(let i=0;i<L;i++){a[i]+=truth[i]+noise*normal(r);b[i]+=truth[i]+noise*normal(r)}if(![128,512,2048].includes(n))continue;
 let y=scale(a,1/n),v=scale(b,1/n),parent=refine(y,fit(y,[bestOne(y)]));
 let asymParent=asym(y,parent),multi=propose(y,parent,"conditional_multi");
 for(let mode of ["peak","residual_scan","conditional","conditional_multi","shape_control"]){let q=mode==="shape_control"||mode==="conditional_multi"?multi:propose(y,parent,mode),p0=mode==="shape_control"?asymParent:parent,d=sub(q.p,p0.p),gain=dot(sub(v,p0.p),sub(v,p0.p))-dot(sub(v,q.p),sub(v,q.p)),se=2*noise/Math.sqrt(n)*norm(d),accept=q.atoms.length===2&&q.atoms.every(t=>t.a>.005)&&gain>2.326*se,model=accept?q:p0,matched=accept&&amp>0&&model.atoms.some((t,j)=>Math.abs(t.c-minorC)<.4&&Math.abs(Math.log(t.w/minorW))<.55&&Math.abs(model.atoms[1-j].c-c)<.45);
 rows.push({seed:seed+48,task,n,mode,actualPeaks,accepted:+accept,matched:+matched,mse:dot(sub(model.p,truth),sub(model.p,truth))/L,parent_mse:dot(sub(parent.p,truth),sub(parent.p,truth))/L,gain_z:se>0?gain/se:0,minor_center:minorC,fit_c0:accept?model.atoms[0].c:(model.atom||model.atoms[0]).c,fit_c1:accept?model.atoms[1].c:NaN});}
 }
 }
 return rows
}
const rows=experiment(Number(process.argv[2]||32));const keys=Object.keys(rows[0]);console.log(keys.join("\t")+"\n"+rows.map(x=>keys.map(k=>x[k]).join("\t")).join("\n"));
