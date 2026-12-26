"""Retrospective duration test using the archived automatic and manual starts.
Run from AirGesture-Recognition. No changes to detection or model files.
"""
from pathlib import Path
from datetime import datetime
import sys, json, hashlib
import pandas as pd
import numpy as np
from scipy.signal import resample_poly

ROOT = Path("results/continuous_50ms")
SOURCE = ROOT/"window_alignment_v1/20261226_181459_420378"
DATA = Path("data/continuous_50ms_annotated_v1")
sys.path.insert(0,str(Path("scripts/inference").resolve()))


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require(test,msg):
    if not test:
        raise ValueError(msg)


def compare(source, model=None, distance=None):
    meta = json.loads((source/"manifest.json").read_text())
    w = pd.read_csv(source/"windows.csv",dtype={"label":str,"ensemble":str})
    rows, scores = [], []
    require(len(meta["runs"])==8, "Expected eight sessions")
    for run in meta["runs"]:
        name = run.split("/")[0]
        print("Checking",name,flush=True)
        df = pd.read_csv(DATA/run/"stream.csv")
        ann = pd.read_csv(DATA/run/"annotations.csv",dtype={"label":str})
        target = "".join(ann.label)
        ref = ann[["start_host_seconds","end_host_seconds"]].to_numpy()
        t = df.host_seconds.to_numpy()
        x = df["ax ay az gx gy gz".split()].to_numpy(float)
        cache = {}
        def classify(k,n):
            if (k,n) not in cache:
                raw = x[k:k+n]
                # Preserve all six channels and suppress aliasing when reducing to 80.
                y = raw if n==80 else resample_poly(raw,4,5,axis=0,padtype="line")
                require(y.shape==(80,6) and np.isfinite(y).all(),"Bad input")
                cache[k,n] = str(model.predict(y)["prediction"])
            return cache[k,n]
        for method in ["confidence","manual"]:
            sub = w[(w.session==name)&(w.method==method)].copy()
            sub = sub.sort_values("segment" if method=="confidence" else "gesture")
            require(len(sub)>0 and (method!="manual" or "".join(sub.label)==target),"Missing rows")
            variants = [("4s",80,0),("5s_forward",100,0)]
            if method=="confidence":
                variants.append(("5s_symmetric",100,-10))
            baseline = {}
            for variant,n,shift in variants:
                seq,correct,gains,losses = [],0,0,0
                for pos,r in enumerate(sub.itertuples()):
                    old = int(r.window_index)
                    require(abs(t[old]-r.start)<1e-6 and abs(t[old+79]-r.end)<1e-6,"Time mismatch")
                    k = max(0,min(old+shift,len(t)-n))
                    left,right = t[k],t[k+n-1]
                    row = dict(session=name,method=method,variant=variant,gesture=r.gesture,
                               segment=r.segment,label=r.label,start=left,end=right,
                               clipped=k!=old+shift,raw_samples=n)
                    if model is not None:
                        pred = classify(k,n)
                        if n==80:
                            require(pred==str(r.ensemble),f"Baseline mismatch at {name} {method} {pos+1}")
                            baseline[pos] = pred
                        seq.append(pred)
                        row["prediction"] = pred
                    if pd.notna(r.gesture):
                        j = int(r.gesture)-1
                        a,b = ref[j]
                        require(target[j]==r.label,"Incorrect reference")
                        row["duration"] = b-a
                        row["coverage"] = 100*max(0,min(right,b)-max(left,a))/(b-a)
                        other = np.maximum(0,np.minimum(right,ref[:,1])-np.maximum(left,ref[:,0]))
                        other[j] = 0
                        row["other_gesture_s"] = other.sum()
                        if model is not None:
                            ok,was = pred==r.label,baseline[pos]==r.label
                            correct += int(ok)
                            gains += int(ok and not was)
                            losses += int(was and not ok)
                            row["change"] = "gain" if ok and not was else "loss" if was and not ok else "unchanged"
                    rows.append(row)
                if model is not None:
                    output = "".join(seq)
                    scores.append(dict(session=name,method=method,variant=variant,target=target,
                        output=output,correct=correct,gains=gains,losses=losses,total=len(target),
                        edits=distance(target,output)))
    details = pd.DataFrame(rows)
    cov = details.groupby(["method","variant"]).agg(matched=("coverage","count"),
        mean_coverage_pct=("coverage","mean"),other_gesture_overlap=("other_gesture_s",lambda x:(x>0).sum()),
        clipped=("clipped","sum"))
    print(cov.round(2).to_string())
    return details,cov,pd.DataFrame(scores)


def main():
    from recognize_continuous_numbers_50ms import validate_frozen_model,edit_distance
    from ensemble_50ms import GestureEnsemble
    meta = json.loads((SOURCE/"manifest.json").read_text())
    require(not meta["timing_only"],"Full four-second results required")
    hashes = dict(meta["hashes"])
    for p in [SOURCE/"manifest.json",SOURCE/"windows.csv",Path(__file__)]:
        hashes[str(p)] = digest(p)
    def verify():
        for p,h in hashes.items():
            require(digest(p)==h,"Source changed: "+p)
    verify()
    config,_ = validate_frozen_model()
    model = GestureEnsemble(config)
    require(np.allclose(model.weights,[.81,.09,.10],rtol=0,atol=1e-8),"Unexpected weights")
    details,cov,s = compare(SOURCE,model,edit_distance)
    summary = s.groupby(["method","variant"])[["total","correct","edits","gains","losses"]].sum()
    summary["CER_pct"] = 100*summary.edits/summary.total
    for method,correct,edits in [("confidence",53,30),("manual",67,13)]:
        r = summary.loc[(method,"4s")]
        require((r.total,r.correct,r.edits)==(80,correct,edits),"Unexpected baseline")
    validate_frozen_model()
    verify()
    out = ROOT/"duration_comparison_v1"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    details.to_csv(out/"windows.csv",index=False)
    cov.to_csv(out/"coverage.csv")
    s.to_csv(out/"sessions.csv",index=False)
    summary.to_csv(out/"summary.csv")
    (out/"manifest.json").write_text(json.dumps(dict(source_hashes=hashes,
        scope="Retrospective. Confidence retains every original detection. Manual bypasses detection.",
        transform="100 to 80 samples via resample_poly 4/5 line padding",
        variants="Forward adds 20 samples at end. Symmetric adds 10 on each side. Clip at stream edges.",
        weights=[.81,.09,.10]),indent=2))
    print("Frozen ensemble. Gains and losses count matched gestures vs each method's 4s baseline.")
    print(summary.to_string())
    print("Automatic edit counts by session")
    print(s[s.method=="confidence"].pivot(index="session",columns="variant",values="edits").to_string())
    print("Baseline and input checks passed. Saved",out)


if __name__=="__main__":
    main()
