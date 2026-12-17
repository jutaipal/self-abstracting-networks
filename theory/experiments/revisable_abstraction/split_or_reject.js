// Revisable abstraction in a factorial motif-variant interaction model.
function experiment(){
 const A=24,B=24,core=16,N=4,sigma=2.5,mu=1.2,margin=.5;
 const scenarios=["stable","revision","reject","heterogeneous","row_cancellation"];
 function rng(seed){return ()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296}}
 function normal(r){return Math.sqrt(-2*Math.log(Math.max(r(),1e-12)))*Math.cos(2*Math.PI*r())}
 function pnorm(z){let t=1/(1+.2316419*Math.abs(z)),p=Math.exp(-z*z/2)/Math.sqrt(2*Math.PI)*t*(.31938153+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return z>=0?p:1-p}
 function holm(p,alpha=.05){let o=p.map((_,i)=>i).sort((a,b)=>p[a]-p[b]),ok=p.map(()=>false);for(let i=0;i<o.length;i++){if(p[o[i]]>alpha/(o.length-i))break;ok[o[i]]=true}return ok}
 let all=Array.from({length:A},(_,i)=>i),inside=all.slice(0,core),outside=all.slice(core);
 let mean=x=>x.reduce((s,v)=>s+v,0)/x.length, row=(x,a)=>mean(x.slice(a*B,(a+1)*B)), group=(x,g)=>mean(g.map(a=>row(x,a)));
 function contrast(x,g,h){return group(x,g)-group(x,h)}
 function rowpred(v){return all.flatMap(a=>Array(B).fill(v[a]))}
 function risk(p,t,subset=all){return mean(subset.flatMap(a=>Array.from({length:B},(_,b)=>(p[a*B+b]-t[a*B+b])**2)))}
 function trial(seed,scenario){
 let r=rng(seed),oldTrue=inside.flatMap(()=>Array(B).fill(mu)),old=oldTrue.map(v=>v+sigma/Math.sqrt(2)*normal(r)),oldmu=mean(old),oldse=sigma/Math.sqrt(2*core*B);
 let truth=all.flatMap(a=>Array.from({length:B},(_,b)=>{if(scenario==="heterogeneous")return r()<.5?-mu:mu;if(scenario==="reject")return 0;if(scenario==="row_cancellation")return a<core?(a<core/2?-mu:mu):0;if(scenario==="revision"){if(a<2)return -mu;if(a<4)return 0;if(a===16||a===17)return mu}return a<core?mu:0}));
 let D=truth.map(v=>v+sigma/Math.sqrt(N)*normal(r)),C=truth.map(v=>v+sigma/Math.sqrt(N)*normal(r)),F=D.map((v,i)=>(v+C[i])/2),se=sigma/Math.sqrt(N*B);
 // candidate row groups are proposed on D, all tests on C; no tests use fitted confirmation coefficients.
 let whole=group(D,inside)<.35 && !(inside.some(a=>row(D,a)<-.6)&&inside.some(a=>row(D,a)>.6)),neg=whole?[]:inside.filter(a=>row(D,a)<-.45),zero=whole?[]:inside.filter(a=>row(D,a)>=-.45&&row(D,a)<.45),keep=inside.filter(a=>!neg.includes(a)&&!zero.includes(a)),ext=outside.filter(a=>row(D,a)>.6);
 let props=[];
 function add(name,g,ref){if(!g.length)return;let val=group(C,g),d,seDiff;if(ref==="old"){d=val-oldmu;seDiff=Math.hypot(se/Math.sqrt(g.length),oldse)}else if(ref==="zero"){d=val;seDiff=se/Math.sqrt(g.length)}else{if(!keep.length)return;d=val-group(C,keep);seDiff=se*Math.sqrt(1/g.length+1/keep.length)}props.push({name,g,d,p:Math.min(1,2*pnorm(Math.abs(d/seDiff))),val,eqp:Math.max(pnorm((val+margin)/(se/Math.sqrt(g.length))),pnorm((margin-val)/(se/Math.sqrt(g.length))))})}
 if(whole)add("context_reject",inside,"old");else{add("negative_split",neg,"keep");add("zero_split",zero,"keep")}add("expand",ext,"zero");
 // Account for both difference and equivalence hypotheses together using Holm.
 let ep=props.find(p=>p.name==="expand");
 if(ep&&keep.length&&!whole){let d=contrast(C,ep.g,keep),sd=se*Math.sqrt(1/ep.g.length+1/keep.length);ep.mergep=Math.max(pnorm((d+margin)/sd),pnorm((margin-d)/sd))}
 let pvalues=props.flatMap(p=>[p.p,p.name==="zero_split"||p.name==="context_reject"?p.eqp:p.mergep??1]),ok=holm(pvalues,.025);
 props.forEach((p,i)=>{p.accept=ok[2*i];p.equiv=ok[2*i+1]});
 // Independent confirmation of within-row heterogeneity; under a row-constant
 // true function Q is central chi-square, known sigma. Chernoff upper-tail
 // bound is conservative and avoids approximating the chi-square p-value.
 let df=A*(B-1),Q=C.reduce((sum,z,i)=>sum+(z-row(C,Math.floor(i/B)))**2/(sigma*sigma/N),0);
 let hp=Q<=df?1:Math.exp(-(Q-df-df*Math.log(Q/df))/2);
 let groups=whole?[inside]:[neg,zero,keep];
 groups=groups.filter(g=>g.length>1);
 if(ext.length>1)groups.push(ext);
 let qrow=0,dfrow=0;
 for(let g of groups){let m=group(C,g);qrow+=g.reduce((a,j)=>a+(row(C,j)-m)**2/(se*se),0);dfrow+=g.length-1}
 let rowhp=qrow<=dfrow||dfrow===0?1:Math.exp(-(qrow-dfrow-dfrow*Math.log(qrow/dfrow))/2);
 let heterogeneity=hp<.0125||rowhp<.0125;
 // Test budget .025 for revision + .025 for heterogeneity (union bound).
 let retained=inside.filter(a=>!props.some(p=>p.accept&&p.name!=="expand"&&p.g.includes(a))),expanded=props.find(p=>p.name==="expand"&&p.accept),pool=retained.concat(expanded&&expanded.equiv?expanded.g:[]),v=all.map(()=>0);
 if(pool.length){let m=group(F,pool);for(let a of pool)v[a]=m}
 if(expanded&&!expanded.equiv){let m=group(F,expanded.g);for(let a of expanded.g)v[a]=m}
 for(let p of props)if(p.accept&&p.name!=="expand"){let m=p.equiv?0:group(F,p.g);for(let a of p.g)v[a]=m}
 // Check naive exact and pooled family detection on identical independent C evidence.
 let cellHits=holm(C.map(x=>Math.min(1,2*pnorm(Math.abs(x)/(sigma/Math.sqrt(N))))));
 let familyP=2*pnorm(Math.abs(group(C,inside))/(se/Math.sqrt(core)));
 // conventional comparators: tune shrinkage on C, refit same coefficients using D+C (no independent test samples consumed).
 let fixed=x=>rowpred(all.map(a=>a<core?group(x,inside):0)), exact=x=>x.slice(), rawrow=x=>rowpred(all.map(a=>row(x,a)));
 let grid=[0,.05,.1,.2,.4,.6,.8,1];
 function shrink(x,l,k){let base=fixed(x),rp=rawrow(x);return x.map((z,i)=>base[i]+l*(rp[i]-base[i])+k*(z-rp[i]))}
 function tune(cands,fn){let best=cands[0],br=Infinity;for(let p of cands){let q=risk(fn(D,...p),C);if(q<br){br=q;best=p}}return fn(F,...best)}
 let ridge=tune(grid.map(l=>[l]),(x,l)=>x.map(z=>z*l));
 let hier=tune(grid.flatMap(l=>grid.map(k=>[l,k])),shrink);
 // A conventional rowwise exception test with the same independent evidence and Holm.
 let cand=all.filter(a=>a<core?Math.abs(row(D,a)-oldmu)>.65:Math.abs(row(D,a))>.6);
 let ph=cand.map(a=>{let base=a<core?oldmu:0,sd=a<core?Math.hypot(se,oldse):se;return 2*pnorm(Math.abs(row(C,a)-base)/sd)});
 let ih=holm(ph),iv=all.map(a=>a<core?group(F,inside):0);
 for(let i=0;i<cand.length;i++)if(ih[i])iv[cand[i]]=row(F,cand[i]);
 let models={exact:exact(F),exact_ridge:ridge,fixed_family:fixed(F),row_unpooled:rawrow(F),hierarchical_shrinkage:hier,individual_revision:rowpred(iv),group_revision:heterogeneity?hier:rowpred(v),group_without_safeguard:rowpred(v)};
 let trueCells=truth.filter(x=>x!==0).length,hit=cellHits.filter((x,i)=>x&&truth[i]!==0).length,falseHit=cellHits.filter((x,i)=>x&&truth[i]===0).length;
 return {seed,scenario,heterogeneity,hp,Q,rowhp,qrow,dfrow,merged_expansion:!!(expanded&&expanded.equiv&&!heterogeneity),oldmu,old_family_p:2*pnorm(Math.abs(oldmu)/oldse),exact_recall:trueCells?hit/trueCells:null,exact_false_hits:falseHit,family_p:familyP,proposals:props,risks:Object.fromEntries(Object.entries(models).map(([m,p])=>[m,risk(p,truth)])),revision_risks:Object.fromEntries(Object.entries(models).map(([m,p])=>[m,risk(p,truth,[0,1,2,3,16,17])])),correct_expansion:expanded?expanded.g.filter(a=>a===16||a===17).length:0,false_expansion:expanded?expanded.g.filter(a=>scenario!=="revision"||a!==16&&a!==17).length:0,negative_members:props.find(p=>p.name==="negative_split"&&p.accept)?.g||[],zero_members:props.find(p=>p.name==="zero_split"&&p.accept&&p.equiv)?.g||[],reject_context:!heterogeneity&&props.some(p=>p.name==="context_reject"&&p.accept&&p.equiv),active_parameters:heterogeneity?null:(pool.length?1:0)+(expanded&&!expanded.equiv?1:0)+props.filter(p=>p.accept&&p.name!=="expand"&&!p.equiv).length};
 }
 let runs=[];for(let scenario of scenarios)for(let seed=18401;seed<18441;seed++)runs.push(trial(seed,scenario));
 return {config:{A,B,core,N,sigma,mu,margin,seedStart:18401,seedEnd:18440},runs};
}
console.log(JSON.stringify(experiment(),null,2));
