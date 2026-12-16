"""Stage 18 runner for CPU servers. No GPU, Torch or SciPy required."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JS = ROOT / "credit.js"
CTX = None


def call(name, data=None):
    global CTX
    arg = json.dumps(data or {}, allow_nan=False, separators=(",", ":"))
    if shutil.which("node") and os.environ.get("CREDIT_JS", "node") == "node":
        raw = subprocess.check_output(["node", str(JS), name], text=True, input=arg)
    else:
        if CTX is None:
            try:
                import quickjs
            except ImportError:
                raise SystemExit("Need Node >=18 or python -m pip install --only-binary=:all: quickjs==1.19.4")
            CTX = quickjs.Context()
            CTX.eval(JS.read_text(encoding="utf-8"))
            CTX.eval("function bridge(n,x){return JSON.stringify(run(n,JSON.parse(x)))}")
        raw = CTX.get("bridge")(name, arg)
    return json.loads(raw)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name+".tmp."+str(os.getpid()))
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True), encoding="utf-8")
    temp.replace(p)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def table(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def freeze(out, cfg):
    out.mkdir(parents=True, exist_ok=True)
    cfg["source"] = {k.name: digest(k) for k in ROOT.iterdir() if k.suffix in (".js", ".py")}
    cfg["js"] = "node" if shutil.which("node") and os.environ.get("CREDIT_JS","node")=="node" else "quickjs"
    p = out / "config.json"
    if p.exists():
        if read(p) != cfg:
            raise SystemExit("Settings or code changed. Choose a new --out directory.")
    elif any(out.iterdir()):
        raise SystemExit("Output directory is nonempty and has no config.json")
    else:
        save(p, cfg)


def synthetic(a):
    rows = []
    bi = a.track=="bidirectional"
    seeds = [170000] if a.smoke else [170000,340000,510000,680000,850000]
    if bi:
        seeds=[s+1000000 for s in seeds]
    fractions = [.25] if a.smoke or bi else [.1,.25,.5]
    freeze(a.out, dict(track=a.track,smoke=a.smoke,seeds=seeds,fractions=fractions))
    for domain in ("inventory","dispatch"):
        for seed in seeds:
            for frac in fractions:
                cfg = dict(domain=domain,seed=seed,train=6 if a.smoke else 32,
                           test=8 if a.smoke else 128, fraction=frac,lambda_=2,
                           cap=32,full=True,reps=100 if a.smoke else (500 if bi else 300))
                cfg["lambda"] = cfg.pop("lambda_")
                path = a.out / f"{domain}_{seed}_{frac}.json"
                if not path.exists():
                    save(path,call("bidirectional" if bi else "study",cfg))
                r = read(path)
                for shift,z in r["evaluation"].items():
                    for k,v in z["vs_base"].items():
                        rows.append(dict(domain=domain,seed=seed,fraction=frac,split=shift,method=k,
                            **r["result"]["diagnostics"].get(k,{}), **v,
                            delta_even=z["vs_even"][k]["delta"],delta_greedy=z["vs_greedy"][k]["delta"]))
                table(a.out/"summary.csv", rows)
                print(domain, seed, frac, "dp shift delta vs base", round(r["evaluation"]["shift"]["vs_base"]["both_dp" if bi else "dp"]["delta"],5),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("track",choices=["test","synthetic","bidirectional","sumo","runtime"])
    parser.add_argument("--out",type=Path)
    parser.add_argument("--project",type=Path,default=Path.cwd())
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--site",choices=["cologne1","ingolstadt1"],default="cologne1")
    parser.add_argument("--net",type=Path)
    parser.add_argument("--transfer-from",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--fraction",type=float,default=.25)
    parser.add_argument("--cap",type=int,default=12)
    parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--train",type=int)
    parser.add_argument("--test-per-profile",type=int)
    parser.add_argument("--full",action="store_true",help="Collect every cut as an audit, separate fitting masks still apply")
    parser.add_argument("--proposal",choices=["demand","rolling"],default="demand")
    parser.add_argument("--only-dp",action="store_true",help="Actually run only DP-selected interior cuts")
    parser.add_argument("--resume",action="store_true",help="Compatibility flag. Verified cache reuse is automatic.")
    a=parser.parse_args()
    if a.workers<1 or a.cap<1 or not 0<=a.fraction<=1 or not 0<a.seed<10000:
        parser.error("Invalid workers, cap, fraction or seed")
    if (a.train is not None and a.train<1) or (a.test_per_profile is not None and a.test_per_profile<1):
        parser.error("Sample sizes must be positive")
    if a.only_dp and a.full:
        parser.error("--only-dp and --full cannot be combined")
    a.project=a.project.resolve()
    a.explicit_out=a.out is not None
    if not a.out:
        a.out=a.project/"runs"/"stage18"/(a.track+("_smoke" if a.smoke else ""))/(a.site+"_"+a.proposal+"_"+str(a.seed) if a.track=="sumo" else "reference")
    a.out=a.out.resolve()
    if a.track=="test":
        print(call("tests"))
    elif a.track in ("synthetic","bidirectional"):
        synthetic(a)
        print(a.out)
    else:
        import traffic
        traffic.main(a)
