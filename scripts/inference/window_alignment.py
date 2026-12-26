"""Offline 80-sample window audit. Run from AirGesture-Recognition at cc2c929.
Use --timing-only for a model-free check. Manual starts are diagnostic only.
"""
import sys, json, argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

src = Path("scripts/inference")
sys.path.insert(0,str(src.resolve()))
from compare_weights import sha, match, candidates
from segment_sweep import segment, sessions

root = Path("results/continuous_50ms")
archives = [root / folder / "segments.csv" for folder in (
    "segmentation_sweep_v1/20261226_003507_606726",
    "independent_validation_v1/20261226_161508_107653",
    "repeat_08_10_v1/20261226_175305_224779")]
runs = sessions + ["ANN_NUM_07/20261226_153123","ANN_NUM_08/20261226_153938",
                   "ANN_NUM_09/20261226_154805","ANN_NUM_10/20261226_174329"]
base = Path("data/continuous_50ms_annotated_v1")
params = (.25,.30,22,28)
methods = ("confidence","center","onset","manual")
models = ("ensemble","rf","cnn","dtw")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit(run, archive, model, distance):
    name = run.split("/")[0]
    print("Checking",name,flush=True)
    df = pd.read_csv(base/run/"stream.csv")
    ann = pd.read_csv(base/run/"annotations.csv",dtype={"label":str})
    t = df.host_seconds.to_numpy(float)
    X = df["ax ay az gx gy gz".split()].to_numpy(float)
    ref = ann[["start_host_seconds","end_host_seconds"]].to_numpy(float)
    target = "".join(ann.label)
    check(len(t)>=80 and len(ann)==10 and len(target)==10 and np.all(np.diff(t)>0)
          and np.isfinite(X).all() and np.all(np.diff(ref.ravel())>0)
          and np.all(np.diff(df["sample"])==1),name+" invalid stream or annotation")
    def mean(x):
        return pd.Series(x).rolling(5,min_periods=1).mean().to_numpy()
    mag = np.linalg.norm(X[:,:3],axis=1)
    det = segment(mean(abs(mag-np.median(mag))),mean(np.linalg.norm(X[:,3:],axis=1)),params)
    d = archive[archive.session==name].reset_index(drop=True)
    check(len(d)==len(det) and np.allclose(t[np.array(det)],d[["start","end"]],atol=1e-6,rtol=0),
          name+" detection boundaries differ from archive")
    paired = match(d,ann)
    cache = {}
    def predict(k):
        if k not in cache:
            cache[k] = model.predict(X[k:k+80])
        return cache[k]
    def clip(k):
        return max(0,min(int(k),len(t)-80))
    plans = {m:[] for m in methods}
    for z,(i,j) in enumerate(det):
        k = int(np.argmin(abs(t-d.window_start[z])))
        opts = candidates(i,j,len(t))
        check(abs(t[k]-d.window_start[z])<1e-6 and k in opts,name+" invalid archive window")
        if model is not None:
            best = max(opts,key=lambda b:predict(b)["score"])
            check(best==k and str(predict(k)["prediction"])==str(d.original[z]),
                  f"{name} segment {z+1} did not reproduce archived selection")
        for m,l in zip(methods[:3],(k,clip((i+j-79)//2),clip(i))):
            plans[m].append((l,paired.get(z),z+1))
    for idx,(start,end) in enumerate(ref):
        plans["manual"].append((clip(np.searchsorted(t,start)),idx,None))
    rows, scores = [], []
    for m,plan in plans.items():
        detail = []
        for k,idx,z in plan:
            left,right = t[k],t[k+79]
            row = dict(session=name,method=m,segment=z,window_index=k,start=left,end=right,
                       gesture=None if idx is None else idx+1, label="extra" if idx is None else target[idx])
            if idx is not None:
                a,b = ref[idx]
                lost_start = min(b-a,max(0,left-a))
                lost_end = min(b-a,max(0,b-right))
                row.update(duration=b-a,offset=left-a,missed_start_s=lost_start,missed_end_s=lost_end,
                           coverage_pct=100*max(0,min(right,b)-max(left,a))/(b-a))
            if model is not None:
                p = predict(k)
                row.update(ensemble=str(p["prediction"]),score=p["score"],
                           **{c:str(p[c+"_prediction"]) for c in models[1:]})
            detail.append(row)
        rows.extend(detail)
        if model is not None:
            for c in models:
                output = "".join(r[c] for r in detail)
                scores.append(dict(session=name,method=m,model=c,target=target,output=output,
                                   edits=distance(target,output),total=len(target),
                                   correct=sum(r[c]==r["label"] for r in detail),
                                   matched=sum(r["gesture"] is not None for r in detail)))
    return rows,scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing-only",action="store_true")
    timing = parser.parse_args().timing_only
    files = archives + [base/r/f for r in runs for f in ("stream.csv","annotations.csv")]
    files += [Path(__file__)] + [src/(f+".py") for f in ("segment_sweep","compare_weights",
                                                        "ensemble_50ms","recognize_continuous_numbers_50ms")]
    hashes = {str(p):sha(p) for p in files}
    frames = [pd.read_csv(p,dtype={"prediction":str,"original":str}) for p in archives]
    dev = frames[0].query("method=='pooled'").rename(columns={"prediction":"original"}).copy()
    dev["session"] = dev.session.str.split("/").str[0]
    archive = pd.concat([dev,frames[1],frames[2].query("session=='ANN_NUM_10'")],ignore_index=True)
    model = distance = None
    if not timing:
        from recognize_continuous_numbers_50ms import validate_frozen_model, edit_distance
        from ensemble_50ms import GestureEnsemble
        cfg,_ = validate_frozen_model()
        model = GestureEnsemble(cfg)
        check(np.allclose(model.weights,[.81,.09,.10],atol=1e-8,rtol=0),"Unexpected weights")
        distance = edit_distance
    rows,scores = [],[]
    for run in runs:
        a,b = audit(run,archive,model,distance)
        rows.extend(a)
        scores.extend(b)
    if not timing:
        validate_frozen_model()
    check(all(sha(f)==h for f,h in hashes.items()),"Input changed during run")
    out = root/"window_alignment_v1"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    w = pd.DataFrame(rows)
    w.to_csv(out/"windows.csv",index=False)
    stats = w.groupby("method").coverage_pct.agg(["count","mean","median"])
    stats["below_50"] = w.coverage_pct.lt(50).groupby(w.method).sum()
    stats.to_csv(out/"coverage.csv")
    print("Manual uses known starts and bypasses detection. Coverage uses marked intervals.")
    print(stats.round(2).to_string())
    if scores:
        s = pd.DataFrame(scores)
        s["CER_pct"] = 100*s.edits/s.total
        s.to_csv(out/"sessions.csv",index=False)
        agg = s.groupby(["method","model"])[["correct","matched","edits","total"]].sum()
        agg["CER_pct"] = 100*agg.edits/agg.total
        agg.to_csv(out/"summary.csv")
        print(agg.round(2).to_string())
        print("Ensemble CER (%) by session")
        print(s[s.model=="ensemble"].pivot(index="session",columns="method",values="CER_pct").to_string())
        print("ANN_NUM_10 ensemble predictions by intended digit")
        print(w[(w.session=="ANN_NUM_10") & w.gesture.notna()].pivot(index=["gesture","label"],columns="method",values="ensemble").to_string())
    (out/"manifest.json").write_text(json.dumps(dict(timing_only=timing,runs=runs,hashes=hashes,
        params=params,samples=80,weights=[.81,.09,.10],matching_iou=.30,
        coverage="intersection with manual interval / manual duration using first and last sample timestamps",
        scope="Retrospective. Automatic methods share detections. Manual is diagnostic only."),indent=2))
    print("Saved",out)


if __name__=="__main__":
    main()
