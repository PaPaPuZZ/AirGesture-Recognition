"""Compare a repeat to archived ANN_NUM_08. Run from AirGesture-Recognition."""
from pathlib import Path
from datetime import datetime
import sys
import copy
import json
import numpy as np
import pandas as pd

src = Path("scripts/inference")
sys.path.insert(0, str(src.resolve()))
import validate_ann07_09 as v

results = Path("results/continuous_50ms")
archive = results/"independent_validation_v1/20261226_161508_107653"
runs = ["ANN_NUM_08/20261226_153938", "ANN_NUM_10/20261226_174329"]
target = "4716820395"


def analyze(name, data, det, rows, distance):
    t, X, ann, ref = data
    d = pd.DataFrame(rows, columns=["start","end"])
    pairs = v.match(d, ann) if rows else {}
    stats = v.metrics(t, det, ref)
    mag = np.linalg.norm(X[:,:3], axis=1)
    def smooth(x):
        return pd.Series(x).rolling(5, min_periods=1).mean().to_numpy()
    a = smooth(abs(mag-np.median(mag)))
    g = smooth(np.linalg.norm(X[:,3:], axis=1))
    if list(det) != v.segment(a,g,v.PARAM):
        raise ValueError("Detector replay failed for "+name)
    spans = t[np.asarray(det,dtype=int).reshape(-1,2)]
    overlap = np.minimum(spans[:,1,None],ref[:,1])-np.maximum(spans[:,0,None],ref[:,0])
    hits = overlap >= .5
    pauses = []
    for i in range(9):
        lo,hi = ref[i,1],ref[i+1,0]
        mask = (t>lo)&(t<hi)
        active = (a[mask]>=.25)|(g[mask]>=.30)
        longest = int(np.max(np.diff(np.flatnonzero(np.r_[True,active,True]))-1))
        pauses.append(dict(pair=target[i:i+2], **{
            name+"_pause_s":round(hi-lo,3), name+"_quiet_samples":longest,
            name+"_merged":bool((hits[:,i]&hits[:,i+1]).any())}))
    for i,r in enumerate(rows):
        r.update(session=name, segment=i+1, matched_digit=target[pairs[i]] if i in pairs else "extra",
                 overlapping_digits="".join(np.array(list(target))[hits[i]]))
    output = "".join(str(r["original"]) for r in rows)
    edits = distance(target,output)
    correct = sum(str(rows[i]["original"])==target[j] for i,j in pairs.items())
    return dict(session=name,target=target,output=output,edits=edits,CER_pct=10*edits,
                correct=correct,recall_pct=10*stats["matched"],**stats), pd.DataFrame(pauses)


def main():
    from recognize_continuous_numbers_50ms import validate_frozen_model, edit_distance
    from ensemble_50ms import GestureEnsemble
    paths = [v.BASE/r/f for r in runs for f in v.FILES]
    paths += [archive/"manifest.json",archive/"segments.csv",Path(__file__)]
    paths += [src/(n+".py") for n in ("validate_ann07_09","segment_sweep","compare_weights",
                                      "ensemble_50ms","recognize_continuous_numbers_50ms")]
    hashes = {str(p):v.sha(p) for p in paths}
    meta = json.loads((archive/"manifest.json").read_text())
    for p,h in meta["source_hashes"].items():
        if p in hashes and hashes[p]!=h:
            raise ValueError("Archived source changed: "+p)
    if v.PARAM != (.25,.30,22,28) or v.WEIGHTS["original"] != [.81,.09,.10]:
        raise ValueError("Unexpected detector or weights")
    data = [v.read_run(v.BASE/run,target) for run in runs]
    config,_ = validate_frozen_model()
    model = GestureEnsemble(config)
    if not np.allclose(model.weights,v.WEIGHTS["original"],rtol=0,atol=1e-8):
        raise ValueError("Unexpected frozen model")
    alt = copy.copy(model)
    alt.weights = np.array(v.WEIGHTS["CNN50"])
    summaries,segments,pauses = [],[],[]
    for run,record in zip(runs,data):
        name = run.split("/")[0]
        print("Evaluating",name,flush=True)
        det,rows = v.infer(*record[:2],model,alt)
        summary,gaps = analyze(name,record,det,rows,edit_distance)
        if name=="ANN_NUM_08":
            old = pd.read_csv(archive/"segments.csv")
            old = old[old.session==name]
            if (summary["output"]!="5992397" or summary["merges"]!=4 or
                [r["window_index"] for r in rows]!=old.window_index.tolist() or
                not np.allclose([[r["start"],r["end"]] for r in rows],old[["start","end"]],rtol=0,atol=1e-7)):
                raise ValueError("ANN_NUM_08 reference mismatch. Check archived code and models.")
        summaries.append(summary)
        pauses.append(gaps)
        segments.extend(rows)
    validate_frozen_model()
    if any(v.sha(p)!=h for p,h in hashes.items()):
        raise ValueError("Input changed during run")
    out = results/"repeat_08_10_v1"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    summary = pd.DataFrame(summaries)
    gaps = pauses[0].merge(pauses[1],on="pair",sort=False)
    for key,df in [("summary",summary),("segments",pd.DataFrame(segments)),("pauses",gaps)]:
        df.to_csv(out/(key+".csv"),index=False)
    (out/"manifest.json").write_text(json.dumps(dict(runs=runs,source_hashes=hashes,
        weights=v.WEIGHTS,primary="original",parameters=v.PARAM,window_samples=80,
        selection="highest original score, earliest tie",iou=.30,merge_overlap_seconds=.5),indent=2))
    print(summary.drop(columns="overlap").to_string(index=False))
    print("Quiet = longest consecutive inactive sample count within the marked pause.")
    print(gaps.rename(columns=lambda c:c.replace("ANN_NUM_","")).to_string(index=False))
    print("ANN_NUM_08 replay and input integrity passed. Saved",out)


if __name__=="__main__":
    main()
