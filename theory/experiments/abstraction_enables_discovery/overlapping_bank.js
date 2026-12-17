// Three-level learned abstraction, revisable interaction domains and further discovery.
function experiment(){
 const n=32,L=16,s1=2/Math.sqrt(32),s2=3/Math.sqrt(2),s3=10,all=Array.from({length:n},(_,i)=>i);
 function rng(seed){return ()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296}}
 function norm(r){return Math.sqrt(-2*Math.log(Math.max(r(),1e-12)))*Math.cos(2*Math.PI*r())}
 function tail(z){let t=1/(1+.2316419*Math.abs(z)),p=Math.exp(-z*z/2)/Math.sqrt(2*Math.PI)*t*(.31938153+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return z>=0?p:1-p}
 function holm(p,alpha=.05){let o=p.map((_,i)=>i).sort((a,b)=>p[a]-p[b]),ok=p.map(()=>false);for(let i=0;i<o.length;i++){if(p[o[i]]>alpha/(o.length-i))break;ok[o[i]]=true}return ok}
 function perm(r){let a=all.slice();for(let i=n-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 const sum=x=>x.reduce((a,b)=>a+b,0),mean=x=>sum(x)/x.length,dot=(a,b)=>sum(a.map((x,i)=>x*b[i])),unit=x=>{let d=Math.sqrt(dot(x,x));return x.map(v=>d?v/d:0)},ind=g=>all.map(i=>+g.includes(i)),sq=x=>x*x;
 function pairRow(x,b){return all.map(i=>mean(b.map(j=>x[i*n+j])))}
 function groupMean(x,g){return g.length?mean(g.map(i=>x[i])):0}
 function test(v,sd){return sd>0?Math.min(1,2*tail(Math.abs(v/sd))):1}
 function score3(x,a,b,c){let z=0;for(let i=0;i<n;i++)if(a[i])for(let j=0;j<n;j++)if(b[j])for(let k=0;k<n;k++)if(c[k])z+=a[i]*b[j]*c[k]*x[(i*n+j)*n+k];return z}
 function eval3(T,a,b,c){return score3(T,a,b,c)/(dot(a,a)*dot(b,b)*dot(c,c)||1)}
 function raw3row(T,b,c){return all.map(i=>{let z=0;for(let j=0;j<n;j++)if(b[j])for(let k=0;k<n;k++)if(c[k])z+=T[(i*n+j)*n+k]*b[j]*c[k];return z/(dot(b,b)*dot(c,c)||1)})}
 function power(M){let v=all.map(i=>1/Math.sqrt(n)),u;for(let t=0;t<20;t++){u=unit(all.map(i=>sum(all.map(j=>M[i*n+j]*v[j]))));v=unit(all.map(j=>sum(all.map(i=>M[i*n+j]*u[i]))))}return {u,v}}
 function trial(seed,scenario){
 let r=rng(seed),pa=perm(r),pb=perm(r),pc=perm(r),ga=pa.slice(0,L),gb=pb.slice(0,L),gc=pc.slice(0,L),neg=ga.slice(0,4),pos=ga.slice(4),ext=pa.slice(L,L+3);
 let familyTruth=[ga,gb,gc],families=[],familyDetails=[];
 for(let g of familyTruth){let D=all.map(i=>(g.includes(i)?2.8:0)+s1*norm(r)),C=all.map(i=>(g.includes(i)?2.8:0)+s1*norm(r));let cand=all.filter(i=>D[i]>1.4);let p=test(groupMean(C,cand),s1/Math.sqrt(cand.length));families.push(p<.01?cand:[]);familyDetails.push({p,n:cand.length,trueMembers:cand.filter(i=>g.includes(i)).length})}
 let [A,B,C]=families;if(!A.length||!B.length||!C.length)throw Error("Empty learned family");
 let pa2=all.map(i=>pos.includes(i)||ext.includes(i)?1.2:neg.includes(i)?-1.2:0),pb2=ind(gb),T2=all.flatMap(i=>all.map(j=>pa2[i]*pb2[j]));
 let D2=T2.map(v=>v+s2*norm(r)),C2=T2.map(v=>v+s2*norm(r)),F2=D2.map((x,i)=>(x+C2[i])/2),rD=pairRow(D2,B),rC=pairRow(C2,B),rF=pairRow(F2,B),se2=s2/Math.sqrt(B.length);
 let pairFamilyP=test(groupMean(rC,A),se2/Math.sqrt(A.length)),pairHits=holm(C2.map(v=>test(v,s2)));
 let proposedNeg=A.filter(i=>rD[i]<-.35),proposedPos=A.filter(i=>!proposedNeg.includes(i)),proposedExt=all.filter(i=>!A.includes(i)&&rD[i]>.65);
 let splitP=proposedNeg.length&&proposedPos.length?test(groupMean(rC,proposedNeg)-groupMean(rC,proposedPos),se2*Math.sqrt(1/proposedNeg.length+1/proposedPos.length)):1;
 let extP=proposedExt.length?test(groupMean(rC,proposedExt),se2/Math.sqrt(proposedExt.length)):1;
 let split=pairFamilyP<.01&&splitP<.01&&groupMean(rC,proposedNeg)<groupMean(rC,proposedPos);
 let expand=pairFamilyP<.01&&extP<.01&&groupMean(rC,proposedExt)>0;
 let Rpos=split?proposedPos:A,Rneg=split?proposedNeg:[],Rext=expand?proposedExt:[];
 let aRev=all.map(i=>Rneg.includes(i)?-1:Rpos.includes(i)||Rext.includes(i)?1:0);
 let sign2=all.map(i=>rF[i]),svd=power(F2);
 let tA=all.map(i=>scenario==="aligned"?(pos.includes(i)?.65:neg.includes(i)?-1.95:0):scenario==="uniform"?(ga.includes(i)?.65:0):scenario==="unrelated"?(ga.includes(i)?(pa.indexOf(i)%2?.65:-.65):0):0);
 let tB=ind(gb),tC=ind(gc),T3=all.flatMap(i=>all.flatMap(j=>all.map(k=>tA[i]*tB[j]*tC[k])));
 let D3=T3.map(v=>v+s3*norm(r)),C3=T3.map(v=>v+s3*norm(r)),F3=D3.map((x,i)=>(x+C3[i])/2);
 let b=ind(B),c=ind(C),frozen=ind(A),trueNonzero=T3.filter(v=>v!==0).length;
 function evaluate(a,bb,cc,groups){let variance=dot(a,a)*dot(bb,bb)*dot(cc,cc),z=variance?score3(C3,a,bb,cc)/(s3*Math.sqrt(variance)):0,p=test(z,1),hit=p<.01;let u=all.map(()=>0);
 if(hit&&groups){let rr=raw3row(F3,bb,cc);for(let g of groups)if(g.length){let m=groupMean(rr,g);for(let i of g)u[i]=m}}else if(hit){let beta=eval3(F3,a,bb,cc);u=a.map(v=>v*beta)}
 // population risk in full factorial by analytical inner products
 let risk=(dot(u,u)*dot(bb,bb)*dot(cc,cc)+dot(tA,tA)*dot(tB,tB)*dot(tC,tC)-2*dot(u,tA)*dot(bb,tB)*dot(cc,tC))/n**3;
 return {p,hit,risk,coefficients:groups?groups.filter(g=>g.length).length:1}}
 let rd=raw3row(D3,b,c),rc=raw3row(C3,b,c),rf=raw3row(F3,b,c),se3=s3/Math.sqrt(B.length*C.length);
 let rowHits=holm(rc.map(v=>test(v,se3)),.01),rowPred=rf.map((v,i)=>rowHits[i]?v:0);
 let rowRisk=u=>(dot(u,u)*dot(b,b)*dot(c,c)+dot(tA,tA)*dot(tB,tB)*dot(tC,tC)-2*dot(u,tA)*dot(b,tB)*dot(c,tC))/n**3;
 let shrink=[0,.05,.1,.2,.4,.6,.8,1].map(l=>({l,v:mean(rd.map((x,i)=>sq(l*x-rc[i])))})).sort((a,b)=>a.v-b.v)[0].l;
 let rawPos=all.filter(i=>rd[i]>.8),rawNeg=all.filter(i=>rd[i]<-.8),rawSign=all.map(i=>rawPos.includes(i)?1:rawNeg.includes(i)?-1:0);
 let exactHits=holm(C3.map(v=>test(v,s3)),.01);
 function bank(vectors,hybrid=false){
 let basis=[];
 for(let v of vectors){let z=v.slice();for(let q of basis){let a=dot(z,q);z=z.map((v,i)=>v-a*q[i])}if(dot(z,z)>1e-8)basis.push(unit(z))}
 let coeffC=basis.map(q=>dot(q,rc)),coeffD=basis.map(q=>dot(q,rd)),coeffF=basis.map(q=>dot(q,rf));
 let hits=holm(coeffC.map(v=>test(v,se3)),.01);
 let u=all.map(i=>sum(basis.map((q,k)=>hits[k]?q[i]*coeffF[k]:0)));
 if(hybrid){
 // Purely predictive residual shrinkage, not a significance test.
 // D-only base fits and C prediction select shrinkage of orthogonal complement.
 let resid=(y,co)=>y.map((v,i)=>v-sum(basis.map((q,k)=>q[i]*co[k])));
 let dres=resid(rd,coeffD),cres=resid(rc,coeffC),fres=resid(rf,coeffF);
 let l=[0,.05,.1,.2,.4,.6,.8,1].map(l=>({l,v:mean(dres.map((x,i)=>sq(l*x-cres[i])))})).sort((a,b)=>a.v-b.v)[0].l;
 u=u.map((v,i)=>v+l*fres[i]);
 }
 return {hit:hits.some(Boolean),risk:rowRisk(u),coefficients:basis.length,accepted:hits.filter(Boolean).length}
 }
 let models={old_revised_bank:bank([frozen,aRev,ind(Rext)]),old_revised_hybrid:bank([frozen,aRev,ind(Rext)],true),old_continuous_bank:bank([frozen,sign2,sign2.map(v=>Math.abs(v))]),old_continuous_hybrid:bank([frozen,sign2,sign2.map(v=>Math.abs(v))],true),frozen:evaluate(frozen,b,c,null),revised:evaluate(aRev,b,c,[Rpos,Rneg,Rext]),continuous_pair:evaluate(sign2,b,c,null),continuous_two_sign:evaluate(sign2,b,c,[all.filter(i=>sign2[i]>.5),all.filter(i=>sign2[i]<-.5)]),svd_pair:evaluate(svd.u,svd.v,c,null),raw_stage3_group:evaluate(rawSign,b,c,[rawPos,rawNeg]),row_holm:{hit:rowHits.some(Boolean),risk:rowRisk(rowPred)},row_shrinkage:{risk:rowRisk(rf.map(v=>v*shrink))},zero:{risk:rowRisk(all.map(()=>0))}};
 return {seed,scenario,familyDetails,pairFamilyP,pairExactRecall:pairHits.filter((x,i)=>x&&T2[i]!==0).length/T2.filter(v=>v!==0).length,splitP,extP,split,expand,Rpos,Rneg,Rext,truePos:pos,trueNeg:neg,trueExt:ext,exactRecall:trueNonzero?exactHits.filter((x,i)=>x&&T3[i]!==0).length/trueNonzero:null,exactAny:exactHits.some(Boolean),rowTrueRecall:tA.some(v=>v)?rowHits.filter((v,i)=>v&&tA[i]!==0).length/tA.filter(v=>v!==0).length:null,models};
 }
 let runs=[];for(let scenario of ["aligned","uniform","unrelated","null"])for(let seed=22201;seed<=22240;seed++)runs.push(trial(seed,scenario));
 return {config:{n,L,s1,s2,s3,seedStart:22201,seedEnd:22240},runs};
}
console.log(JSON.stringify(experiment(),null,2));
