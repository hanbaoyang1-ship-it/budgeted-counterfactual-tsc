"""Two-level paired bootstrap for the independent per-seed traffic experiments."""
from pathlib import Path
import csv
import sys
from statistics import mean
from random import Random
from run import table,read

def main():
    roots=[Path(x) for x in sys.argv[1:]]
    if not roots:
        raise SystemExit("python stage18/report.py runs/stage18/sumo/cologne1_demand_*")
    first=None
    seen=set()
    data=[]
    quality=0
    for root in roots:
        cfg=read(root/"config.json")
        if cfg["smoke"]:
            raise ValueError("Refusing to pool smoke runs")
        key={k:v for k,v in cfg.items() if k not in ("seed","transfer")}
        key["transfer"]=bool(cfg["transfer"])
        if first is None:
            first=key
        if key!=first or cfg["seed"] in seen:
            raise ValueError("Pool only independent seeds with identical experimental settings on one site")
        seen.add(cfg["seed"])
        quality+=len(read(root/"quality.json")["flags"])
        with (root/"evaluation.csv").open(encoding="utf-8-sig") as file:
            data.append(list(csv.DictReader(file)))
    methods=sorted({r["method"] for r in data[0]})
    profiles=sorted({r["profile"] for r in data[0]})
    out=[]
    for prof in profiles:
        for ref in ("base","proposal","both_greedy","both_even","f_dp","both_greedy_ls"):
            if ref not in methods:
                continue
            for test in ("both_dp","both_dp_ls","agree","f_dp"):
                if test not in methods or test==ref:
                    continue
                for field in ("cost","arrival600","arrival900"):
                    groups=[]
                    hashes=set()
                    for rows in data:
                        def group(m):
                            return {r["route_sha"]:float(r[field]) for r in rows if r["profile"]==prof and r["method"]==m}
                        a,b=group(test),group(ref)
                        if a.keys()!=b.keys() or len(a)!=first["ntest"] or hashes.intersection(a):
                            raise ValueError("Unpaired or duplicated test routes")
                        groups.append([a[k]-b[k] for k in sorted(a)])
                        hashes.update(a)
                    rand=Random(17001)
                    bs=[]
                    for _ in range(3000):
                        bs.append(mean(sum(rand.choices(g,k=len(g)))/len(g) for g in rand.choices(groups,k=len(groups))))
                    bs.sort()
                    out.append(dict(profile=prof,metric=field,method=test,reference=ref,
                                    n_seeds=len(groups),n_routes=len(hashes),test_minus_reference=mean(map(mean,groups)),
                                    lower=bs[75],upper=bs[2925],all_quality_flags=quality))
    folder=roots[0].parent
    target=folder/("paired_"+first["site"]+"_"+first["proposal"]+"_"+"_".join(map(str,sorted(seen)))+".csv")
    table(target,out)
    print("Unadjusted intervals.",len(data),"seeds.",quality,"flags, inspect quality.json.",target)

if __name__=="__main__":
    main()
