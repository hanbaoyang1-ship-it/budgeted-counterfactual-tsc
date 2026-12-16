"""Standalone SUMO protocol. Uses only the net.xml assets from the previous project."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import itertools
import sys
import subprocess
import random
import time
import hashlib
import xml.etree.ElementTree as ET
from statistics import mean
from run import save, read, table, call, freeze, digest

T = 900
N = 421


def network(path):
    root = ET.parse(path).getroot()
    tl = root.findall("tlLogic")
    if not tl or len(set(k.get("id") for k in tl)) != 1:
        raise ValueError("Expected one traffic-light controller in "+str(path))
    main = next((k for k in tl if k.get("programID")=="0"),tl[0])
    name = main.get("id")
    phases = []
    for p in main.findall("phase"):
        state = p.get("state")
        if any(c in "Gg" for c in state) and not any(c in "yYu" for c in state):
            phases.append((state,float(p.get("duration","20"))))
    if len(phases)<2:
        raise ValueError("Expected multiple green stages")
    lanes = {}
    for e in root.findall("edge"):
        if e.get("function","normal")!="normal":
            continue
        for l in e.findall("lane"):
            allow=l.get("allow","all").split()
            forbid=l.get("disallow","").split()
            if ("all" not in allow and "passenger" not in allow) or "all" in forbid or "passenger" in forbid:
                continue
            pts=[list(map(float,p.split(",")[:2])) for p in l.get("shape","").split()]
            if len(pts)<2:
                continue
            dx=pts[-1][0]-pts[0][0]
            dy=pts[-1][1]-pts[0][1]
            lanes[(e.get("id"),l.get("index"))]=(l.get("id"),int(abs(dx)>abs(dy)),float(l.get("length")))
    routes=[set(),set()]
    served=[set() for _ in phases]
    info={}
    for c in root.findall("connection"):
        if c.get("tl")!=name or c.get("dir")=="t" or "linkIndex" not in c.attrib:
            continue
        src,dst=c.get("from"),c.get("to")
        key=(src,c.get("fromLane"))
        if key not in lanes or (dst,c.get("toLane")) not in lanes:
            continue
        idx=int(c.get("linkIndex"))
        lane,axis,length=lanes[key]
        active=[j for j,(s,_) in enumerate(phases) if 0<=idx<len(s) and s[idx] in "Gg"]
        if not active:
            continue
        for j in active:
            served[j].add(lane)
        info[lane]=(axis,max(1,length/7.5))
        routes[axis].add((src,dst))
    if not all(routes) or not all(served):
        raise ValueError("Network has a vehicle-free phase or lacks one approach axis. Verify net.xml.")
    return dict(tls=name,phases=phases,routes=[sorted(x) for x in routes],
                served=[sorted(s) for s in served],info=info)


def locate(a):
    if a.net:
        return a.net.resolve(strict=True)
    name=a.site+".net.xml"
    roots=[a.project/"stage14"/"assets",a.project/"stage17_site_matched_queue"/"assets",
           a.project/"stage17_matched_queue"/"assets"]
    for root in roots:
        if root.is_dir():
            matches=sorted(root.rglob(name))
            if matches:
                return matches[0].resolve()
    raise SystemExit("Pass --net /absolute/path/to/"+name+" (use the Stage 14 or Stage 17 site assets).")


def demand(geo,profile,seed,orient,dest):
    r=random.Random(seed)
    rows=[]
    for j in range(N):
        t=r.randrange(600)
        if profile=="pulse" and r.random()<.30:
            t=r.randrange(250,350)
        ratio={"steady":.5,"bias":.75,"mid":.8 if t<300 else .2,
               "late":.8 if t<450 else .2,"gradual":.8-.6*max(0,min(1,(t-180)/240)),
               "pulse":.5}[profile]
        axis=orient if r.random()<ratio else 1-orient
        src,dst=r.choice(geo["routes"][axis])
        rows.append((t,j,src,dst))
    rows.sort()
    xml=ET.Element("routes")
    ET.SubElement(xml,"vType",id="car18",vClass="passenger",sigma="0.5")
    for t,j,src,dst in rows:
        v=ET.SubElement(xml,"vehicle",id=f"v{j}",type="car18",depart=str(t),departLane="best",departSpeed="max")
        ET.SubElement(v,"route",edges=src+" "+dst)
    raw=ET.tostring(xml,encoding="utf-8",xml_declaration=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.read_bytes()!=raw:
        raise ValueError("Route file changed: "+str(dest))
    if not dest.exists():
        tmp=dest.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(dest)
    return dict(profile=profile,seed=seed,orient=orient,path=str(dest),
                sha256=hashlib.sha256(raw).hexdigest(),times=[x[0] for x in rows])


def dot(w,x):
    if len(w)!=len(x):
        raise ValueError("Model dimension mismatch")
    return sum(a*b for a,b in zip(w,x))


def select(rule,x,j):
    if isinstance(rule,int):
        return j<rule
    if isinstance(rule,list):
        return dot(rule,x)>0
    return dot(rule["left"],x)>0 and dot(rule["right"],x)>0


class Controller:
    """5 s decisions. 3 s yellow + 2 s all red on every switch. Simulation only."""
    def __init__(self,g,proposal):
        self.g=g
        self.proposal=proposal
        self.phase=0
        self.age=0
        self.ema=[0.,0.]
        self.target=[]
        self.changed=0

    def choose(self,conn,t):
        g=self.g
        groups=g["served"]
        p=self.phase
        age=self.age
        state=g["phases"][p][0]
        d={l:min(1.,conn.lane.getLastStepVehicleNumber(l)/v[1]) for l,v in g["info"].items()}
        q={l:min(1.,conn.lane.getLastStepHaltingNumber(l)/v[1]) for l,v in g["info"].items()}
        for ax in (0,1):
            self.ema[ax]+=(mean(v for l,v in d.items() if g["info"][l][0]==ax)-self.ema[ax])/3
        if p==0 and age==0:
            ratio=(self.ema[0]-self.ema[1])/max(1e-8,sum(self.ema))
            self.target=[]
            for (_,native),lanes in zip(g["phases"],groups):
                sign=mean(1-2*g["info"][l][0] for l in lanes)
                tweak=10 if ratio*sign>.1 else -10 if ratio*sign<-.1 else 0
                goal=5 if native<15 else max(15,min(50,5*round(native/5)+tweak))
                self.target.append(goal)
        target=self.target[p]
        if age<max(5,target-15):
            return False,False,None
        if age>=min(60,target+15):
            return True,True,None
        qs=[mean(q[l] for l in lanes) for lanes in groups]
        ds=[mean(d[l] for l in lanes) for lanes in groups]
        alt=max(v for i,v in enumerate(qs) if i!=p)
        gap=alt-qs[p]
        base=True if gap>.1 else False if gap<-.1 else age>=target
        nxt=(p+1)%len(groups)
        diff=.45*(qs[nxt]-qs[p])+.55*(ds[nxt]-ds[p])
        offer=age>=target if self.proposal=="rolling" or abs(diff)<.04 else diff>0
        if base==offer or t>=600:
            return base,base,None
        sign=int(offer)-int(base)
        x=[1.,sign,age/60,target/60,sign*(age-target)/15,qs[p],qs[nxt],alt,ds[p],ds[nxt],
           sign*gap,sign*diff,sign*(ds[p]-qs[p]),sign*(ds[nxt]-qs[nxt]),max(ds),mean(ds),
           abs(self.ema[0]-self.ema[1]),float(g["phases"][p][1]<15)]
        return base,offer,x

    def colors(self,advance):
        state=self.g["phases"][self.phase][0]
        if advance:
            self.phase=(self.phase+1)%len(self.g["phases"])
            self.changed+=1
            self.age=0
            yellow="".join("y" if c in "Gg" else "r" for c in state)
            return [(3,yellow),(2,"r"*len(state))]
        self.age+=5
        return [(5,state)]


def roll(job):
    route,net,home,binary,proposal,reverse,policy,path=job
    if path.exists():
        return read(path)
    sys.path.insert(0,str(Path(home)/"tools"))
    import traci
    ctrl=Controller(network(net),proposal)
    args=[binary,"-n",str(net),"-r",route["path"],"--step-length","1","--seed",str(route["seed"]),
          "--no-step-log","true","--duration-log.disable","true","--time-to-teleport","-1",
          "--xml-validation","never","--collision.action","warn"]
    events=[]
    at=[]
    taken=0
    scheduled=arrived=tele=coll=area=0
    curve=[0]
    start=time.perf_counter()
    traci.start(args,numRetries=30,verbose=False)
    try:
        for t in range(0,T,5):
            base,offer,x=ctrl.choose(traci,t)
            action=base
            if x is not None:
                take=select(policy,x,len(events))
                taken+=int(take)
                action=offer if take!=reverse else base
                events.append(x)
                at.append(t)
            for duration,state in ctrl.colors(action):
                traci.trafficlight.setRedYellowGreenState(ctrl.g["tls"],state)
                for _ in range(duration):
                    traci.simulationStep()
                    now=int(traci.simulation.getTime())
                    while scheduled<N and route["times"][scheduled]<now:
                        scheduled+=1
                    arrived+=traci.simulation.getArrivedNumber()
                    tele+=traci.simulation.getStartingTeleportNumber()
                    coll+=traci.simulation.getCollidingVehiclesNumber()
                    if arrived>scheduled:
                        raise ValueError("Vehicle accounting failed")
                    area+=scheduled-arrived
                    if now==600:
                        at600=arrived
            curve.append(area/N)
        if now!=T or scheduled!=N:
            raise ValueError("Unexpected end of simulation")
    finally:
        traci.close()
    data=dict(cost=area/N,arrival600=at600/N,arrival900=arrived/N,unfinished=N-arrived,
              events=events,at=at,taken=taken,teleports=tele,collisions=coll,
              switches=ctrl.changed,curve=curve,wall=time.perf_counter()-start)
    save(path,data)
    return data


def main(a):
    home=Path(os.environ.get("SUMO_HOME",a.project/"runs"/"sumo_128_manylinux2014"/"sumo")).resolve()
    binary=str(Path(os.environ.get("SUMO_BINARY",home/"bin"/"sumo")).resolve())
    os.environ["SUMO_HOME"]=str(home)
    if not (home/"tools"/"traci").is_dir():
        raise SystemExit("SUMO_HOME/tools/traci missing. Use the SUMO 1.28.0 package root.")
    proc=subprocess.run([binary,"--version"],capture_output=True,text=True,timeout=20)
    if proc.returncode:
        raise SystemExit(f"SUMO --version failed ({proc.returncode}). Check the instance and binary before training.")
    version=proc.stdout.splitlines()[0]
    if not version.startswith("Eclipse SUMO sumo 1.28.0"):
        raise SystemExit("Expected SUMO 1.28.0. Got "+version)
    net=locate(a)
    geo=network(net)
    print(version,net,len(geo["phases"]),"green stages",flush=True)
    call("tests")
    if a.track=="runtime":
        print("Version, network parsing and estimator checks passed. Run sumo --smoke to verify TraCI.")
        return
    count=a.train or (3 if a.smoke else 32)
    ntest=a.test_per_profile or (1 if a.smoke else 12)
    seed=21000000+a.seed*10000+(500000000 if a.site=="ingolstadt1" else 0)+(200000000 if a.smoke else 0)
    if count>4000 or ntest>1000:
        raise ValueError("Too many routes for split allocation")
    train_profiles=["steady","bias","mid","gradual"]
    test_profiles=["steady","gradual","late","pulse"]
    transfer=a.transfer_from
    if transfer and not a.explicit_out:
        raise SystemExit("Choose an independent --out for transfer.")
    if transfer:
        source=read(transfer/"config.json")
        if source["net"]==digest(net) or source.get("transfer"):
            raise ValueError("Use a directly trained source on a different geometry")
        if source["site"]==a.site or source["proposal"]!=a.proposal:
            raise ValueError("Transfer requires a different site with the same proposal")
        if source["source"] != {k.name:digest(k) for k in Path(__file__).resolve().parent.iterdir() if k.suffix in (".js",".py")}:
            raise ValueError("Source model was built by a different version")
        if source["smoke"] and not a.smoke:
            raise ValueError("Cannot transfer smoke models to formal runs")
    cfg=dict(track=a.track,net=digest(net),binary=digest(binary),version=version,site=a.site,seed=seed,
             fraction=a.fraction,cap=a.cap,full=a.full,only=a.only_dp,smoke=a.smoke,
             train=count,ntest=ntest,proposal=a.proposal,transfer=digest(transfer/"models.json") if transfer else None)
    out=a.out
    freeze(out,cfg)
    def route(i,profile,split,orientation):
        return demand(geo,profile,seed+i,orientation,out/"routes"/split/f"{profile}_{seed+i}.rou.xml")
    train=[] if transfer else [route(i,train_profiles[i%4],"train",(i//4)%2) for i in range(count)]
    test=[route(5000+j*1000+i,p,"test",i%2) for j,p in enumerate(test_profiles) for i in range(ntest)]
    routes=train+test
    if len({r["sha256"] for r in routes})!=len(routes):
        raise ValueError("Duplicate routes")
    save(out/"routes.json",routes)
    def job(r,label,rev,w):
        return (r,net,str(home),binary,a.proposal,rev,w,out/"cache"/str(r["seed"])/(label+".json"))
    def batch(pool,jobs,stage):
        results=[]
        print(f"{stage}: {len(jobs)} jobs, {sum(j[-1].exists() for j in jobs)} cached",flush=True)
        for i,row in enumerate(pool.map(roll,jobs,chunksize=1),1):
            results.append(row)
            if i==len(jobs) or i%20==0:
                print(stage,i,"/",len(jobs),flush=True)
        return results
    train_rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        if not transfer:
            ends=batch(pool,[job(t,"path_"+k,k=="r",9999) for k in ("f","r") for t in train],"endpoints")
            paths={"f":ends[:count],"r":ends[count:]}
            for k in paths:
                for i,x in enumerate(paths[k]):
                    train_rows.append(dict(seed=train[i]["seed"],type=k,cut=len(x["at"]),**metrics(x)))
            ep={k:[x["events"] for x in s] for k,s in paths.items()}
            settings=dict(fraction=a.fraction,cap=a.cap,full=a.full,only=a.only_dp,seed=seed)
            settings["lambda"]=2
            design=call("biplan",dict(**ep,**settings))
            save(out/"design.json",design)
            # Freeze selected indices before collecting interior costs.
            queries=[]
            bank={}
            for k,other in (("f","r"),("r","f")):
                bank[k]=[]
                for i,row in enumerate(paths[k]):
                    m=len(row["at"])
                    if m==0 and abs(row["cost"]-paths[other][i]["cost"])>1e-8:
                        raise ValueError("Endpoints differed without a disagreement")
                    v=[None]*(m+1)
                    v[0]=paths[other][i]
                    v[m]=row
                    bank[k].append(v)
                    queries.extend((k,i,j) for j in design["queries"][k][i] if 0<j<m)
            jobs=[job(train[i],f"cut_{k}_{j}",k=="r",j) for k,i,j in queries]
            branches=batch(pool,jobs,"interior")
            for (k,i,j),x in zip(queries,branches):
                parent=paths[k][i]
                if x["taken"]!=j or x["at"][:j]!=parent["at"][:j] or x["events"][:j]!=parent["events"][:j]:
                    raise ValueError(f"Prefix replay mismatch at {k}/{i}/{j}")
                bank[k][i][j]=x
                train_rows.append(dict(seed=train[i]["seed"],type=k,cut=j,**metrics(x)))
            table(out/"train_costs.csv",train_rows)
            save(out/"compute.json",dict(actual_train_runs=len(train_rows),dp_runs=2*count+design["B"],
                 all_forward_interior=design["availableF"],
                 all_reverse_interior=design["availableR"],
                 summed_train_wall_sec=sum(r["wall"] for r in train_rows)))
            values={"v"+k:[[x["cost"] if x else None for x in v] for v in bank[k]] for k in bank}
            res=call("bifit",dict(**ep,**values,plan=design))
            save(out/"models.json",res)
            table(out/"diagnostics.csv",[dict(method=k,**v) for k,v in res["diagnostics"].items()])
            short=[]
            for k in bank:
                sign=1 if k=="f" else -1
                for i,v in enumerate(bank[k]):
                    for j,(l,r) in enumerate(zip(v,v[1:])):
                        if l is None or r is None:
                            continue
                        t=paths[k][i]["at"][j]
                        if l["at"][j]!=t or r["at"][j]!=t or l["events"][j]!=r["events"][j]:
                            raise ValueError("First divergent intervention failed to match")
                        end=(t+60)//5
                        early=sign*(l["curve"][end]-r["curve"][end])
                        total=sign*(l["cost"]-r["cost"])
                        short.append(dict(direction=k,seed=train[i]["seed"],t=t,gain60=early,
                                          gain900=total,strict_flip=int(early*total<0)))
            table(out/"horizon_audit.csv",short)
        else:
            res=read(transfer/"models.json")
            save(out/"models.json",res)
        names=["f_dp","r_dp","both_dp","agree","f_even","f_greedy","both_even","both_greedy",
               "both_even_ls","both_greedy_ls","both_dp_ls","both_random","both_endpoint","both_full","f_full"]
        policies={"base":0,"proposal":9999}
        policies.update({name:res["models"][name] for name in names if name in res["models"]})
        tests=list(itertools.product(test,policies))
        evals=batch(pool,[job(t,"eval_"+k,False,policies[k]) for t,k in tests],"test")
    raw=[dict(seed=t["seed"],profile=t["profile"],route_sha=t["sha256"],method=k,**metrics(row))
         for (t,k),row in zip(tests,evals)]
    table(out/"evaluation.csv",raw)
    flags=[r for r in train_rows+raw if r["collisions"] or r["teleports"] or r["unfinished"]]
    save(out/"quality.json",dict(flags=flags,n_test=len(raw)))
    summaries=[]
    for profile in test_profiles:
        group=[r for r in raw if r["profile"]==profile]
        for field in ("cost","arrival600","arrival900"):
            rows=[{r["method"]:r[field] for r in group if r["seed"]==s} for s in sorted({r["seed"] for r in group})]
            for ref in ("base","proposal","both_even","both_greedy","f_dp"):
                if ref not in policies:
                    continue
                comp=call("paired",dict(rows=rows,reference=ref,reps=100 if a.smoke else 3000,seed=seed))
                for k,z in comp.items():
                    z["lower"]=z.pop("wins")
                    z["higher"]=z.pop("losses")
                    summaries.append(dict(profile=profile,metric=field,reference=ref,method=k,**z))
    table(out/"paired.csv",summaries)
    print("Finished",len(raw),"test records.",len(flags),"quality flags.",out)


def metrics(row):
    return {k:row[k] for k in ("cost","arrival600","arrival900","unfinished","taken","switches",
                               "teleports","collisions","wall")}
