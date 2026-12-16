"""Compare two Stage 18 training-label horizons on identical counterfactual rollouts.

Requires the original stage18 package and SUMO 1.28.0. Start from the project
root. Output is in seconds per scheduled vehicle. Each run is cached.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys

HORIZONS = (900, 1800)
CONTROLLERS = ("both_greedy", "both_dp", "both_full")


def run_trial(job):
    sys.path.insert(0, str(job["project"] / "stage18"))
    import traffic

    traffic.T = HORIZONS[-1]
    result = traffic.roll((job["route"], job["net"], job["home"], job["binary"],
                           "demand", job["reverse"], job["policy"], job["path"]))
    if len(result["curve"]) != HORIZONS[-1]//5+1:
        raise ValueError(f"Wrong cached simulation horizon: {job['path']}")
    return result


def fit_bank(stage18, endpoint_rows, design, bank, horizon):
    values = {
        "v" + side: [[result["curve"][horizon//5] for result in group] for group in bank[side]]
        for side in ("f", "r")
    }
    features = {side: [row["events"] for row in endpoint_rows[side]] for side in ("f", "r")}
    fit = stage18.call("bifit", dict(**features, **values, plan=design))
    return {k: fit["models"][k] for k in CONTROLLERS}


def quality(row):
    return dict(unfinished=row["unfinished"], teleports=row["teleports"], collisions=row["collisions"])


def compare(rows, test, ref):
    indexed = {(r["seed"], r["method"]): r for r in rows}
    groups = {}
    for row in rows:
        if row["method"] != test:
            continue
        other = indexed[row["seed"], ref]
        if row["route_sha256"] != other["route_sha256"]:
            raise ValueError("Invalid route pairing")
        groups.setdefault(row["profile"], []).append(row["cost_1800"] - other["cost_1800"])
    values = [x for g in groups.values() for x in g]
    rng = random.Random(812341)
    draws = sorted(mean(x for group in groups.values() for x in rng.choices(group, k=len(group)))
                   for _ in range(4000))
    out = dict(method=test, reference=ref, routes=len(values), mean_delta=mean(values),
               lower=draws[100], upper=draws[3900], wins=sum(x < -1e-9 for x in values),
               ties=sum(abs(x) <= 1e-9 for x in values), losses=sum(x > 1e-9 for x in values))
    return dict(**out, **{p: mean(group) for p, group in sorted(groups.items())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--net", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/stage18/label_horizon/cologne1"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--train", type=int, default=8)
    parser.add_argument("--test-per-profile", type=int, default=4)
    parser.add_argument("--seed", type=int, default=98634000)
    args = parser.parse_args()
    if not (1 <= args.train <= 1000 and 1 <= args.test_per_profile <= 1000 and args.workers > 0
            and 0 < args.seed < 2100000000):
        parser.error("Check train count, test count, workers and seed.")
    args.project = args.project.resolve()
    sys.path.insert(0, str(args.project / "stage18"))
    import run as stage18
    import traffic

    net = (args.net or args.project / "stage14" / "assets" / "cologne1.net.xml").resolve(strict=True)
    home = Path(os.environ.get("SUMO_HOME", str(args.project/"runs/sumo_128_manylinux2014/sumo"))).resolve()
    bin_name = "sumo.exe" if os.name == "nt" else "sumo"
    binary = Path(os.environ.get("SUMO_BINARY", str(home/"bin"/bin_name))).resolve(strict=True)
    os.environ["SUMO_HOME"] = str(home)
    os.environ["PATH"] = os.pathsep.join(p.strip('"') for p in os.get_exec_path())
    if not (home/"tools"/"traci").is_dir():
        parser.error("Set SUMO_HOME to the original SUMO 1.28.0 package directory.")
    version = subprocess.check_output([str(binary), "--version"], text=True, timeout=20).splitlines()[0]
    if not version.startswith("Eclipse SUMO sumo 1.28.0"):
        parser.error(f"Unexpected SUMO version: {version}")
    stage18.call("tests")
    geo = traffic.network(net)
    out = args.out.resolve()
    stage18.freeze(out, dict(track="label_horizon", runner=stage18.digest(__file__),
                             seed=args.seed, net=stage18.digest(net), binary=stage18.digest(binary),
                             horizons=list(HORIZONS), train=args.train, test=args.test_per_profile,
                             proposal="demand"))
    train_profiles = ("steady", "bias", "mid", "gradual")
    test_profiles = ("steady", "gradual", "late", "pulse")

    def route(offset, profile, prefix, orient):
        seed = args.seed+offset
        return traffic.demand(geo, profile, seed, orient, out/"routes"/prefix/f"{profile}_{seed}.rou.xml")

    training = [route(i,train_profiles[i%4],"train",(i//4)%2) for i in range(args.train)]
    tests = [route(2000+j*1000+i,p,"test",i%2) for j,p in enumerate(test_profiles)
             for i in range(args.test_per_profile)]
    if len({r["sha256"] for r in training+tests})!=len(training)+len(tests):
        raise ValueError("Duplicate route hashes.")
    stage18.save(out/"routes.json", {"train":training,"test":tests})

    def job(route, tag, policy, reverse=False):
        return dict(project=args.project, net=net, home=str(home), binary=str(binary), route=route,
                    reverse=reverse, policy=policy, path=out/"cache"/str(route["seed"])/(tag+".json"))

    def collect(pool, jobs, label):
        print(label, len(jobs), "runs", flush=True)
        rows = []
        for i, result in enumerate(pool.map(run_trial,jobs,chunksize=1),1):
            rows.append(result)
            if i%20==0 or i==len(jobs):
                print(label,i,"/",len(jobs),flush=True)
        return rows

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        sides = ("f","r")
        endpoints = {side: collect(pool,[job(r,f"path_{side}",9999,side=="r") for r in training],
                                   f"Train endpoints {side}") for side in sides}
        features = {side:[result["events"] for result in endpoints[side]] for side in sides}
        design = stage18.call("biplan", dict(**features,seed=args.seed,fraction=.25,cap=12,
                                             full=True, **{"lambda":2}))
        stage18.save(out/"design.json",design)
        bank = {"f":[],"r":[]}
        queries = []
        for side,other in (("f","r"),("r","f")):
            for i, endpoint in enumerate(endpoints[side]):
                n = len(endpoint["events"])
                if n == 0 and endpoint["curve"] != endpoints[other][i]["curve"]:
                    raise ValueError("Different endpoint curves with no disagreements.")
                cut_results = [endpoints[other][i]]+[None]*max(0,n-1)
                if n:
                    cut_results.append(endpoint)
                bank[side].append(cut_results)
                queries.extend((side,i,j) for j in range(1,n))
        branches = collect(pool,[job(training[i],f"cut_{side}_{j}",j,side=="r") for side,i,j in queries],
                           "Training interior")
        for (side,i,j), result in zip(queries,branches):
            endpoint = endpoints[side][i]
            if (result["taken"]!=j or result["at"][:j]!=endpoint["at"][:j] or
                    result["events"][:j]!=endpoint["events"][:j]):
                raise ValueError(f"Replay mismatch at {side} / route {i} / cut {j}")
            bank[side][i][j] = result
        fits = {str(t): fit_bank(stage18,endpoints,design,bank,t) for t in HORIZONS}
        stage18.save(out/"label_models.json",fits)
        policies = {"base":0, "proposal":9999}
        policies.update({f"{m}_label{t}":w for t,ms in fits.items() for m,w in ms.items()})
        checks = [(r,k,p) for r in tests for k,p in policies.items()]
        evaluations = collect(pool,[job(r,f"eval_{k}",p) for r,k,p in checks],"Held-out tests")

    rows = [dict(seed=r["seed"],profile=r["profile"],route_sha256=r["sha256"],method=k,
                 cost_900=result["curve"][180],cost_1800=result["cost"],
                 arrival_1800=1-result["unfinished"]/traffic.N,interventions=result["taken"],**quality(result))
            for (r,k,_),result in zip(checks,evaluations)]
    stage18.table(out/"evaluation.csv",rows)
    contrasts = [(f"{m}_label1800",f"{m}_label900") for m in CONTROLLERS]
    contrasts += [(f"{m}_label{t}","proposal") for t in HORIZONS for m in CONTROLLERS]
    contrasts += [(f"both_dp_label{t}",f"both_greedy_label{t}") for t in HORIZONS]
    contrasts.append(("proposal","base"))
    stage18.table(out/"paired.csv",[compare(rows,a,b) for a,b in contrasts])
    training_runs = [v for group in endpoints.values() for v in group]+branches
    stage18.save(out/"quality.json",{
        "train_runs":len(training_runs),"evaluation_runs":len(evaluations),
        "train_flags":sum(any(quality(r).values()) for r in training_runs),
        "evaluation_flags":sum(any(quality(r).values()) for r in evaluations),
        "cut_budget":design["B"],
    })
    print(out,flush=True)


if __name__ == "__main__":
    main()
