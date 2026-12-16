/* Stage 18. No external libraries. All designs are chosen before reading cut costs.
   Rows = proposal/base disagreements along the proposal path. Cost is minimized. */
"use strict";
const range=n=>Array.from({length:n},(_,i)=>i);
const zeros=n=>Array(n).fill(0);
const sum=a=>a.reduce((s,x)=>s+x,0);
const mean=a=>sum(a)/a.length;
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const mv=(A,v)=>A.map(r=>dot(r,v));
const sub=(x,y)=>x.map((t,i)=>t-y[i]);
const sq=x=>dot(x,x);
function assert(b,msg){if(!b) throw Error(msg)}
function rng(s){
  let v=s>>>0;
  return ()=>{ v=(v+0x6d2b79f5)>>>0; let t=v;
    t=Math.imul(t^(t>>>15),t|1);
    t^=t+Math.imul(t^(t>>>7),t|61);
    return ((t^(t>>>14))>>>0)/4294967296; };
}
function gram(X,d){
  let G=range(d).map(()=>zeros(d));
  for(const x of X) for(let i=0;i<d;i++) for(let j=0;j<d;j++) G[i][j]+=x[i]*x[j];
  return G;
}
function inverse(G,lambda){
  const n=G.length;
  let a=G.map((r,i)=>r.map((v,j)=>v+(i===j?lambda:0)).concat(range(n).map(j=>+(j===i))));
  for(let i=0;i<n;i++){
    let p=a[i][i]; assert(p>1e-12,"non-positive pivot");
    a[i]=a[i].map(v=>v/p);
    for(let j=0;j<n;j++)if(j!==i){
      let q=a[j][i];
      for(let k=0;k<2*n;k++)a[j][k]-=q*a[i][k];
    }
  }
  return a.map(r=>r.slice(n));
}
// c[l][r] = within-segment sum of squares in the prediction influence metric.
// Compute at O(m*d^2 + m^2*d) using the bilinear form <z,G z'>.
function scatter(X,inv,G){
  const n=X.length, Z=inv?X.map(x=>mv(inv,x)):X;
  const V=inv?Z.map(z=>mv(G,z)):Z;
  let c=range(n+1).map(()=>zeros(n+1));
  for(let l=0;l<n;l++){
    let a=zeros(X[0].length),b=a.slice(),ss=0;
    for(let i=l;i<n;i++){
      for(let j=0;j<a.length;j++){a[j]+=Z[i][j]; b[j]+=V[i][j];}
      ss+=dot(Z[i],V[i]);
      c[l][i+1]=Math.max(0,ss-dot(a,b)/(i-l+1));
    }
  }
  return c;
}
function solvePath(c,cap){
  const m=c.length-1;
  if(!m)return [{loss:0,cuts:[0]}];
  const last=Math.min(m,1+cap), best=[zeros(m+1).fill(Infinity)], prev=[[]], paths=[];
  best[0][0]=0;
  for(let k=1;k<=last;k++){
    best[k]=zeros(m+1).fill(Infinity); prev[k]=zeros(m+1);
    for(let j=k;j<=m;j++)for(let h=k-1;h<j;h++){
      let r=best[k-1][h]+c[h][j];
      if(r<best[k][j]){best[k][j]=r;prev[k][j]=h;}
    }
    let cuts=[m],j=m;
    for(let a=k;a>0;a--){j=prev[a][j];cuts.unshift(j);}
    paths.push({loss:best[k][m],cuts});
  }
  return paths;
}
function allocate(choices,B){
  let best=zeros(B+1).fill(Infinity), trace=[];
  best[0]=0;
  for(let opts of choices){
    let nxt=zeros(B+1).fill(Infinity), at=zeros(B+1);
    for(let b=0;b<=B;b++)for(let k=0;k<opts.length&&k<=b;k++){
      const r=best[b-k]+opts[k].loss;
      if(r<nxt[b]){nxt[b]=r;at[b]=k;}
    }
    trace.push(at);best=nxt;
  }
  assert(isFinite(best[B]),"impossible cut budget");
  let b=B, out=[];
  for(let i=choices.length-1;i>=0;i--){
    const k=trace[i][b]; out.unshift(choices[i][k].cuts); b-=k;
  }
  return out;
}
function plan(q){
  const {paths,fraction,seed,lambda,cap,full}=q;
  assert(fraction>=0&&fraction<=1&&lambda>0&&Number.isInteger(cap)&&cap>=1,"invalid settings");
  const X=paths.flat(), n=X.length;
  assert(n,"no disagreements in this training batch");
  let d=X[0].length;
  assert(X.every(x=>x.length===d&&x.every(Number.isFinite)),"bad causal features");
  let G=gram(X,d), inv=inverse(G,lambda);
  let cost=paths.map(x=>scatter(x,inv,G));
  const sizes=paths.map(x=>x.length), room=sizes.map(m=>Math.max(0,m-1));
  const limits=room.map(m=>Math.min(m,cap));
  const B=q.budget===undefined?Math.min(sum(limits),Math.round(fraction*sum(room))):q.budget;
  assert(Number.isInteger(B)&&B>=0&&B<=sum(limits),"budget infeasible");
  const edge=sizes.map(m=>m?[0,m]:[0]);
  let methods={endpoint:edge};
  const options=cost.map(c=>solvePath(c,cap));
  const dp=allocate(options,B);
  // Proportional route quotas subject to the same cap.
  let quota=zeros(paths.length);
  for(let b=0;b<B;b++){
    let winner=-1,score=-Infinity;
    for(let i=0;i<paths.length;i++)if(quota[i]<limits[i]){
      let s=room[i]*(b+1)/sum(room)-quota[i];
      if(s>score){score=s;winner=i;}
    }
    quota[winner]++;
  }
  const uniform=(m,k)=>m?range(k+2).map(j=>Math.round(j*m/(k+1))):[0];
  methods.even=sizes.map((m,i)=>uniform(m,quota[i]));
  const random=rng(seed);
  function ranked(i,score,k){
    let rank=range(room[i]).map(j=>[score(j+1),j+1]);
    rank.sort((a,b)=>b[0]-a[0]||a[1]-b[1]);
    return edge[i].concat(rank.slice(0,k).map(x=>x[1])).sort((a,b)=>a-b);
  }
  methods.random=paths.map((x,i)=>ranked(i,()=>random(),quota[i]));
  methods.jump=paths.map((x,i)=>ranked(i,j=>sq(sub(x[j-1],x[j])),quota[i]));
  methods.local=options.map((o,i)=>o[quota[i]].cuts);
  methods.raw=allocate(paths.map(x=>solvePath(scatter(x),cap)),B);
  // A strong competitor uses the same loss, adding the best split globally each round.
  let greedy=edge.map(s=>s.slice());
  function bestSplit(i){
    let s=greedy[i],c=cost[i], best=[-Infinity,-1,i];
    if(s.length-2>=limits[i])return best;
    for(let k=1;k<s.length;k++){
      let a=s[k-1],b=s[k];
      for(let t=a+1;t<b;t++){
        let delta=c[a][b]-c[a][t]-c[t][b];
        if(delta>best[0])best=[delta,t,i];
      }
    }
    return best;
  }
  let possible=paths.map((_,i)=>bestSplit(i));
  for(let b=0;b<B;b++){
    let [,j,i]=possible.reduce((a,v)=>v[0]>a[0]?v:a);
    assert(j>0,"greedy budget"); greedy[i].push(j);greedy[i].sort((a,b)=>a-b);
    possible[i]=bestSplit(i);
  }
  methods.greedy=greedy; methods.dp=dp;
  if(full)methods.full=sizes.map(m=>range(m+1));
  let stats={};
  for(let name in methods){
    let loss=0,count=0;
    methods[name].forEach((cuts,i)=>{
      assert(cuts[0]===0&&cuts[cuts.length-1]===sizes[i],"missing endpoint");
      for(let j=1;j<cuts.length;j++){
        assert(cuts[j]>cuts[j-1],"duplicate cut");
        loss+=cost[i][cuts[j-1]][cuts[j]];
      }
      count+=Math.max(0,cuts.length-2);
    });
    if(name!=="endpoint"&&name!=="full")assert(count===B,"budget mismatch");
    stats[name]={loss,extra:count,total:2*paths.length+count};
  }
  for(let k in stats)if(k!=="full")assert(stats.dp.loss<=stats[k].loss+1e-7,"DP not optimal");
  return {methods,stats,B,available:sum(room),events:n,lambda,d};
}
// Each estimator can access only its specified measurements.
function fit(q){
  let {paths,design,values}=q, {d,lambda,methods}=design;
  const X=paths.flat(), G=gram(X,d),A=inverse(G,lambda), models={},diagnostics={};
  function estimate(name,ls){
    let b=zeros(d),compressed=[],labels=[];
    methods[name].forEach((cuts,i)=>{
      let x=paths[i], f=values[i];
      if(!x.length)assert(Math.abs(f[0]-f[f.length-1])<1e-7,"m=0 mismatch");
      let telescoping=0;
      for(let j=1;j<cuts.length;j++){
        let l=cuts[j-1],r=cuts[j];
        assert(Number.isFinite(f[l])&&Number.isFinite(f[r]),"missing cut");
        let gain=f[l]-f[r], size=r-l, total=zeros(d);
        telescoping+=gain;
        for(let h=l;h<r;h++){
          for(let v=0;v<d;v++)total[v]+=x[h][v];
          labels.push(gain/size);
        }
        for(let v=0;v<d;v++)b[v]+=total[v]*gain/size;
        if(ls)compressed.push(total.map(z=>z/Math.sqrt(size)));
      }
      assert(Math.abs(telescoping-(f[0]-f[x.length]))<1e-6,"gain accounting");
    });
    let key=name+(ls?"_ls":"");
    models[key]=mv(ls?inverse(gram(compressed,d),lambda):A,b);
    diagnostics[key]={...design.stats[name],labels};
  }
  for(let name in methods)estimate(name,false);
  for(let name of ["even","dp","greedy","endpoint"])if(methods[name])estimate(name,true);
  const oracle=diagnostics.full;
  for(let key in models){
    let s=diagnostics[key];
    if(oracle){
      let pred=sq(mv(X,sub(models[key],models.full)));
      s.score_mse=pred/X.length;
      s.label_mse=sq(sub(s.labels,oracle.labels))/X.length;
      if(!key.endsWith("_ls"))assert(pred<=s.loss*s.label_mse*X.length+1e-6,"projection bound");
    }
  }
  for(let key in diagnostics)delete diagnostics[key].labels;
  return {models,diagnostics};
}
function paired(rows,reference,reps,seed){
  const keys=Object.keys(rows[0]),n=rows.length, output={};
  for(let k of keys){
    let r=rng(seed),cost=rows.map(x=>x[k]),dif=rows.map(x=>x[k]-x[reference]);
    let bs=range(reps).map(()=>{let s=0;for(let j=0;j<n;j++)s+=dif[Math.floor(r()*n)];return s/n;}).sort((a,b)=>a-b);
    output[k]={n,mean:mean(cost),delta:mean(dif),lo:bs[Math.floor(.025*reps)],hi:bs[Math.floor(.975*reps)],
      wins:dif.filter(x=>x<0).length,losses:dif.filter(x=>x>0).length};
  }
  return output;
}

// Reverse roll-in uses the shared endpoints in reverse order. Oriented labels
// always estimate gains from choosing the proposal, irrespective of direction.
function biplan(q){
  const {f,r,cap,fraction,full}=q;
  assert(f.length===r.length,"unpaired paths");
  const counts=p=>p.map(x=>Math.max(0,x.length-1));
  const room=p=>sum(counts(p).map(x=>Math.min(cap,x)));
  let B=Math.min(room(f),room(r),Math.round(fraction*sum(counts(f))));
  let out={B,routes:f.length,availableF:sum(counts(f)),availableR:sum(counts(r)),designs:{}};
  for(let [k,paths] of [["f",f],["r",r],["both",f.concat(r)]]){
    if(q.only&&k!=='both')continue;
    let d=plan({...q,paths,budget:B});
    let keep=k==="f"?["endpoint","random","even","jump","local","raw","greedy","dp"]:
                      ["endpoint","random","even","greedy","dp"];
    if(full)keep.push("full");
    if(q.only)keep=["dp"];
    for(let m of Object.keys(d.methods))if(!keep.includes(m)){delete d.methods[m];delete d.stats[m];}
    for(let s of Object.values(d.stats))s.total=2*f.length+s.extra;
    out.designs[k]=d;
  }
  out.queries={f:f.map(()=>[]),r:r.map(()=>[])};
  for(let k of ["f","r","both"]){
    if(!out.designs[k])continue;
    let all=out.designs[k].methods;
    for(let name of Object.keys(all))all[name].forEach((arr,i)=>{
      let dir=k==="r"||i>=f.length?"r":"f", idx=i%f.length;
      let a=out.queries[dir][idx];
      for(let j of arr)if(!a.includes(j))a.push(j);
    });
  }
  for(let dir of ["f","r"]) for(let a of out.queries[dir])a.sort((a,b)=>a-b);
  return out;
}
function bifit(q){
  let {f,r,vf,vr,plan:bp}=q;
  let oriented=vr.map(row=>row.map(x=>x===null?null:-x));
  let models={},diagnostics={},parts;
  for(let k of ["f","r","both"]){
    let design=bp.designs[k];
    if(!design)continue;
    let paths=k==="f"?f:k==="r"?r:f.concat(r);
    let values=k==="f"?vf:k==="r"?oriented:vf.concat(oriented);
    let a=fit({paths,values,design});
    for(let m in a.models){models[k+"_"+m]=a.models[m];diagnostics[k+"_"+m]=a.diagnostics[m];}
    if(k==="both"){
      let baseDesign={...design,methods:{dp:design.methods.dp}};
      parts=[0,1].map(part=>{
        let start=part*f.length,end=start+f.length;
        let methods={dp:design.methods.dp.slice(start,end)};
        return fit({paths:paths.slice(start,end),values:values.slice(start,end),design:{...baseDesign,methods}}).models.dp;
      });
    }
  }
  models.agree={left:parts[0],right:parts[1]};
  diagnostics.agree={extra:bp.B,total:bp.B+2*f.length};
  return {models,diagnostics};
}
function decision(policy,x,j){
  if(typeof policy==="number")return j<policy;
  if(Array.isArray(policy))return dot(policy,x)>0;
  return dot(policy.left,x)>0&&dot(policy.right,x)>0;
}
function bidirectional(cfg){
  let {domain,seed,train,test,reps}=cfg;
  let forward=range(train).map(i=>episode(domain,seed+i,false,Infinity));
  let reverse=range(train).map(i=>episode(domain,seed+i,false,Infinity,true));
  let f=forward.map(t=>t.events),r=reverse.map(t=>t.events);
  let bp=biplan({...cfg,f,r}),actual=2*train;
  function measure(row,i,rev){
    let m=row.events.length,v=Array(m+1).fill(null);
    v[0]=(rev?forward:reverse)[i].cost;
    if(!m)assert(v[0]===row.cost,"different endpoints at m=0");
    v[m]=row.cost;
    for(let j of bp.queries[rev?"r":"f"][i])if(j&&j<m){
      let o=episode(domain,seed+i,false,j,rev);
      assert(o.used===j&&o.choiceTimes.slice(0,j).join()===row.choiceTimes.slice(0,j).join(),"cut mismatch");
      v[j]=o.cost;actual++;
    }
    return v;
  }
  let vf=forward.map((o,i)=>measure(o,i,false)),vr=reverse.map((o,i)=>measure(o,i,true));
  const result=bifit({f,r,vf,vr,plan:bp});
  let evaluation={};
  for(let shift of [false,true]){
    const policies={base:0,proposal:Infinity,...result.models};
    let rows=range(test).map(i=>{
      let row={};
      for(let key in policies)row[key]=episode(domain,seed+100000+(shift?200000:0)+i,shift,policies[key]).cost;
      return row;
    });
    evaluation[shift?"shift":"iid"]={vs_base:paired(rows,"base",reps,seed),vs_even:paired(rows,"both_even",reps,seed),
        vs_greedy:paired(rows,"both_greedy",reps,seed),vs_forward:paired(rows,"f_dp",reps,seed),rows};
  }
  return {cfg,B:bp.B,available:bp.designs.f.available,actual_train_episodes:actual,design:bp,result,evaluation};
}
/* Independent, reproducible synthetic environments. No test-driven tuning. */
function episode(domain,seed,shift,policy,rev=false){
  let random=rng(seed), T=96, cost=0, events=[], used=0, choiceTimes=[];
  function act(t,base,offer,x){
    if(base===offer)return base;
    const j=events.length;
    events.push(x);choiceTimes.push(t);
    let take=decision(policy,x,j);
    if(take)used++;
    return (rev?!take:take)?offer:base;
  }
  if(domain==="inventory"){
    // Regular replenishment arrives after three periods. An urgent lot costs a premium.
    let stock=11, pipe=[3,3,3], forecast=3, last=3;
    for(let t=0;t<T;t++){
      let rate=shift?(t%32<8?7:2):(t%48<24?2.3:4.1);
      let demand=0;
      for(let k=0;k<10;k++)demand+=+(random()<rate/10);
      stock+=pipe.shift();
      let normal=Math.min(5,Math.max(0,Math.round(4*forecast+2-stock-sum(pipe))));
      let base=+(stock<3),offer=+(stock<forecast+1.5&&stock+sum(pipe)<3*forecast+4);
      let s=offer-base;
      let z=[1,stock/8,pipe[0]/5,pipe[1]/5,forecast/5,last/6,normal/5,
             (forecast-stock)/6,Math.max(0,forecast-stock)/6,Math.min(1,(T-t)/5)];
      let urgent=act(t,base,offer,z.map(v=>s*v).concat([1]));
      stock+=urgent*4;pipe.push(normal);
      let lost=Math.max(0,demand-stock);
      stock=Math.max(0,stock-demand);
      cost+=lost*6+stock*.35+urgent*5.5+normal*.30;
      last=demand;forecast=.75*forecast+.25*demand;
    }
  }else if(domain==="dispatch"){
    // Two heterogeneous machines, a setup cost when a job changes machine type.
    let rem=[0,0],kind=[0,1],prior=0;
    for(let t=0;t<T;t++){
      let inter=1+Math.floor(random()*(shift?4:5));
      rem=rem.map(z=>Math.max(0,z-inter));
      let type=+(random()<(shift?(t%32<16?.9:.1):.5)),work=1+Math.floor(random()*5);
      let proc=range(2).map(i=>work+(type===i?0:2)+2*(kind[i]!==type));
      let base=+(rem[1]+proc[1]<rem[0]+proc[0]);
      let offer=type;
      let b=base,a=offer;
      let x=[1,rem[b]/10,rem[a]/10,proc[b]/8,proc[a]/8,work/5,+(prior===type),
        +(kind[a]===type),+(kind[b]===type),(rem[a]+proc[a]-rem[b]-proc[b])/8,
        Math.min(1,(T-t)/5),Math.min(rem[a],rem[b])/10];
      let server=act(t,base,offer,x);
      rem[server]+=proc[server];kind[server]=type;prior=type;
      cost+=rem[server];
    }
  }else throw Error("bad domain");
  return {events,cost:cost/T,used,choiceTimes};
}
function study(cfg){
  let {domain,seed,train,test,fraction,lambda,cap,full,reps}=cfg;
  let data=range(train).map(i=>episode(domain,seed+i,false,Infinity));
  let paths=data.map(row=>row.events);
  let design=plan({paths,seed,fraction,lambda,cap,full});
  let actual=0;
  const values=data.map((row,i)=>{
    let m=row.events.length,f=Array(m+1).fill(null);
    f[m]=row.cost;
    f[0]=episode(domain,seed+i,false,0).cost;actual+=2;
    assert(m||f[0]===row.cost,"unexplained divergence");
    let need=new Set(Object.values(design.methods).flatMap(c=>c[i]));
    for(let j of need)if(j&&j<m){
      let o=episode(domain,seed+i,false,j);
      assert(o.used===j&&o.choiceTimes.slice(0,j).join()===row.choiceTimes.slice(0,j).join(),"prefix");
      f[j]=o.cost;actual++;
    }
    return f;
  });
  const result=fit({paths,design,values});
  let evaluation={};
  for(let shift of [false,true]){
    const policies={base:0,proposal:Infinity,...result.models};
    let rows=range(test).map(i=>{
      let r={};
      for(let key in policies)r[key]=episode(domain,seed+100000+(shift?200000:0)+i,shift,policies[key]).cost;
      return r;
    });
    evaluation[shift?"shift":"iid"]={vs_base:paired(rows,"base",reps,seed),vs_even:paired(rows,"even",reps,seed),vs_greedy:paired(rows,"greedy",reps,seed),rows};
  }
  return {cfg,events:design.events,B:design.B,available:design.available,
          actual_train_episodes:actual,design,result,evaluation};
}
function tests(){
  let paths=[[[1,0],[1,1],[1,1],[1,4]],[[1,3],[1,-1],[1,2]],[],[[1,2]]];
  let values=[[8,7,9,5,6],[4,2,2,3],[5],[4,3]];
  let checked=0;
  for(let b=0;b<=5;b++){
    let design=plan({paths,seed:42,fraction:b/5,lambda:1,cap:4,full:true});
    let G=gram(paths.flat(),2),A=inverse(G,1);
    let C=paths.map(x=>scatter(x,A,G));
    let best=Infinity;
    for(let mask=0;mask<32;mask++){
      let j=0,count=0,loss=0;
      paths.forEach((x,i)=>{
        let start=0;
        for(let k=1;k<=x.length;k++){
          if(k===x.length||(mask&(1<<j++))){
            loss+=C[i][start][k]; start=k;
            if(k<x.length)count++;
          }
        }
      });
      if(count===b)best=Math.min(loss,best);
    }
    assert(Math.abs(best-design.stats.dp.loss)<1e-9,"failed exhaustive partition");
    let a=fit({paths,design,values});
    let partial={...design,methods:{dp:design.methods.dp}};
    let hidden=values.map((v,i)=>v.map((t,j)=>partial.methods.dp[i].includes(j)?t:null));
    let a2=fit({paths,design:partial,values:hidden});
    assert(sq(sub(a.models.dp,a2.models.dp))<1e-16,"leakage");
    if(b===5)assert(a.diagnostics.dp.score_mse<1e-16,"full recovery");
    // Exact risk check. Unmeasured residual v=(I-P)e with E[ee']=I.
    let n=paths.flat().length, risk=0;
    for(let i=0;i<n;i++){
      let a=range(n).map(j=>+(i===j)),at=0;
      for(let h=0;h<paths.length;h++){
        let cuts=design.methods.dp[h];
        for(let j=1;j<cuts.length;j++){
          let l=at+cuts[j-1],r=at+cuts[j],mu=mean(a.slice(l,r));
          for(let u=l;u<r;u++)a[u]-=mu;
        }
        at+=paths[h].length;
      }
      let score=mv(paths.flat(),mv(A,[0,1].map(j=>dot(paths.flat().map(x=>x[j]),a))));
      risk+=sq(score);
    }
    assert(Math.abs(risk-design.stats.dp.loss)<1e-9,"risk formula mismatch");
    checked++;
  }
  for(let d of ["inventory","dispatch"]){
    let a=episode(d,79,false,Infinity),b=episode(d,79,false,a.events.length);
    assert(a.cost===b.cost&&a.used===b.used,"mismatch");
    let cfg={domain:d,seed:30,train:5,test:4,fraction:.25,lambda:1,cap:6,reps:100};
    let p=study({...cfg,full:true}),q=study({...cfg,full:false});
    assert(sq(sub(p.result.models.dp,q.result.models.dp))===0,"audit leak");
  }
  let t={domain:"dispatch",train:8,test:4,seed:8080,cap:4,fraction:.25,lambda:2,reps:100};
  let one=bidirectional({...t,full:true}),two=bidirectional({...t,full:false});
  for(let k of Object.keys(two.result.models)) assert(JSON.stringify(one.result.models[k])===JSON.stringify(two.result.models[k]),"directional audit leaked");
  let only=biplan({f:paths,r:paths,cap:4,fraction:.5,seed:17,lambda:1,only:true});
  assert(Object.values(only.queries).flat().reduce((a,v)=>a+Math.max(0,v.length-2),0)===only.B,"budget-only queries");
  let single=bifit({plan:only,f:paths,r:paths,vf:values,vr:values.map(s=>s.slice().reverse())});
  assert(single.models.both_dp.every(Number.isFinite),"budget-only fit");
  return {risk_check:true,budget_only:true,bidirectional_invariance:true,exhaustive_budgets:checked,audit_invariance:true,full_recovery:true,domains:2};
}
function run(name,cfg){
  if(name==="biplan")return biplan(cfg);
  if(name==="bifit")return bifit(cfg);
  if(name==="bidirectional")return bidirectional(cfg);
  if(name==="tests")return tests();
  if(name==="plan")return plan(cfg);
  if(name==="fit")return fit(cfg);
  if(name==="study")return study(cfg);
  if(name==="paired")return paired(cfg.rows,cfg.reference,cfg.reps,cfg.seed);
  throw Error("unknown command");
}
if(typeof module!=="undefined"&&typeof require!=="undefined"){
  if(require.main===module){
    let name=process.argv[2]||"tests";
    let cfg=name==="tests"?{}:JSON.parse(require("fs").readFileSync(0,"utf8"));
    process.stdout.write(JSON.stringify(run(name,cfg))+"\n");
  }
}
