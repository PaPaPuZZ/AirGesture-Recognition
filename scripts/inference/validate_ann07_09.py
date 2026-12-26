"""Offline comparison for three prespecified single-writer recordings. Run from repository root."""
import copy
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("scripts/inference")
sys.path.insert(0, str(SRC.resolve()))
from compare_weights import candidates, match, sha
from segment_sweep import segment, metrics

RUNS = {
    "ANN_NUM_07/20261226_153123": "8173059264",
    "ANN_NUM_08/20261226_153938": "4716820395",
    "ANN_NUM_09/20261226_154805": "2915476083",
}
BASE = Path("data/continuous_50ms_annotated_v1")
PARAM = (.25, .30, 22, 28)
WEIGHTS = {"original": [.81, .09, .10], "CNN50": [.30, .50, .20]}
FILES = ("stream.csv", "sensor_events.csv", "annotation_summary.json", "annotations.csv")


def read_run(folder, target):
    meta = json.loads((folder / FILES[2]).read_text())
    df = pd.read_csv(folder / FILES[0])
    ann = pd.read_csv(folder / FILES[3], dtype={"label": str})
    t = df.host_seconds.to_numpy(float)
    X = df["ax ay az gx gy gz".split()].to_numpy(float)
    ref = ann[["start_host_seconds", "end_host_seconds"]].to_numpy(float)
    dt = np.diff(df.t_ms.to_numpy(float))
    if not (meta["stream_validation_pass"] is True and meta["annotation_validation_pass"] is True
            and meta["completed_annotations"] == 10 and meta["unfinished_start_host_seconds"] is None
            and str(meta["target"]) == target == "".join(ann.label)
            and list(ann.gesture_id) == list(range(1, 11))
            and pd.read_csv(folder / FILES[1]).empty
            and len(t) == 1994 and np.all(np.diff(df["sample"]) == 1)
            and np.isfinite(X).all() and np.all(np.linalg.norm(X[:, :3], axis=1) > 0)
            and np.isfinite(t).all() and np.all(np.diff(t) > 0)
            and 99 < t[-1] - t[0] < 101 and np.median(dt) == 50
            and np.all((dt > 0) & (dt <= 51))
            and np.all(np.diff(ref.ravel()) > 0) and t[0] <= ref.min() and ref.max() <= t[-1]):
        raise ValueError(f"Recording differs from expected capture or failed validation in {folder}")
    return t, X, ann, ref


def infer(t, X, original, alt):
    def smooth(z):
        return pd.Series(z).rolling(5, min_periods=1).mean().to_numpy()
    mag = np.linalg.norm(X[:, :3], axis=1)
    det = segment(smooth(abs(mag - np.median(mag))), smooth(np.linalg.norm(X[:, 3:], axis=1)), PARAM)
    cache, rows = {}, []
    for i, j in det:
        options = candidates(i, j, len(X))
        for k in options:
            if k not in cache:
                cache[k] = original.predict(X[k:k+80])
        left = max(options, key=lambda k: cache[k]["score"])
        a = cache[left]
        b = alt.predict(X[left:left+80])
        rows.append(dict(start=t[i], end=t[j], window_index=left, window_start=t[left],
                         window_end=t[left+79], original=str(a["prediction"]), CNN50=str(b["prediction"]),
                         original_score=a["score"], CNN50_score=b["score"]))
    return det, rows


def main():
    paths = [BASE / run / f for run in RUNS for f in FILES]
    paths.append(SRC / Path(__file__).name if (SRC / Path(__file__).name).resolve() == Path(__file__).resolve() else Path(__file__))
    paths += [SRC / (name + ".py") for name in ("compare_weights", "segment_sweep",
                                                "ensemble_50ms", "recognize_continuous_numbers_50ms")]
    hashes = {str(p): sha(p) for p in paths}
    data = {run: read_run(BASE / run, target) for run, target in RUNS.items()}
    print("All three recordings passed input checks.")
    from recognize_continuous_numbers_50ms import validate_frozen_model, edit_distance
    from ensemble_50ms import GestureEnsemble
    config, _ = validate_frozen_model()
    original = GestureEnsemble(config)
    if not np.allclose(original.weights, WEIGHTS["original"], atol=1e-8, rtol=0):
        raise ValueError("Unexpected frozen weights")
    alt = copy.copy(original)
    alt.weights = np.array(WEIGHTS["CNN50"])
    sessions, segments, gestures, detection = [], [], [], []
    for run, (t, X, ann, ref) in data.items():
        name = run.split("/")[0]
        print("Processing", name, flush=True)
        det, rows = infer(t, X, original, alt)
        pairs = match(pd.DataFrame(rows, columns=["start", "end"]), ann) if rows else {}
        rev = {v: k for k, v in pairs.items()}
        stat = metrics(t, det, ref)
        detection.append(dict(session=name, **stat))
        for i, row in enumerate(rows):
            segments.append(dict(session=name, segment=i+1, gesture=int(pairs[i])+1 if i in pairs else "",
                                 extra=i not in pairs, after_last=row["start"] >= ref[-1, 1], **row))
        for j, label in enumerate(ann.label):
            row = rows[rev[j]] if j in rev else {}
            gestures.append(dict(session=name, gesture=j+1, label=label, matched=bool(row),
                                 **{m: row.get(m, "miss") for m in WEIGHTS}))
        for m in WEIGHTS:
            output = "".join(row[m] for row in rows)
            edits = edit_distance(RUNS[run], output)
            sessions.append(dict(session=name, model=m, target=RUNS[run], output=output,
                                 edits=edits, CER_pct=100*edits/len(RUNS[run])))
    validate_frozen_model()
    if any(sha(p) != h for p, h in hashes.items()):
        raise RuntimeError("An input changed during evaluation")
    g, s, d = map(pd.DataFrame, (gestures, sessions, detection))
    n = len(g)
    summary = []
    for m in WEIGHTS:
        g[m+"_correct"] = g[m] == g.label
        errors = int(s.loc[s.model == m, "edits"].sum())
        summary.append(dict(model=m, edits=errors, total=n, CER_pct=100*errors/n,
                            correct=int(g[m+"_correct"].sum())))
    g["change"] = np.select([~g.original_correct & g.CNN50_correct,
                             g.original_correct & ~g.CNN50_correct], ["corrected", "regressed"], "same correctness")
    digits = g.groupby("label").agg(total=("label","size"), matched=("matched","sum"),
                                    original=("original_correct","sum"), CNN50=("CNN50_correct","sum")).reset_index()
    d.loc[len(d)] = ["ALL"] + d.drop(columns="session").sum().tolist()
    d["precision_pct"] = 100*d.matched/d.detected.replace(0, np.nan)
    d["recall_pct"] = 100*d.matched/(d.matched+d["miss"])
    out = Path("results/continuous_50ms/independent_validation_v1") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    for key, table in (("sessions", s), ("summary", pd.DataFrame(summary)), ("segmentation", d),
                       ("digits", digits), ("gestures", g), ("segments", pd.DataFrame(segments))):
        table.to_csv(out / (key+".csv"), index=False)
        if key not in ("segments","gestures"):
            print("\n"+key.upper(), table.round(2).to_string(index=False), sep="\n")
    print("\nCNN50 changes on annotated gestures")
    print(g.loc[g.original != g.CNN50, ["session","gesture","label","original","CNN50","change"]].to_string(index=False))
    manifest = dict(runs=RUNS, source_hashes=hashes, weights_RF_CNN_DTW=WEIGHTS,
                    segmentation_accel_gyro_gap_min=PARAM, smoothing=5, gravity="whole stream median",
                    selector="maximum original score, earliest tie", window_samples=80, rejection=False,
                    matching_iou=.30, primary="sum of per-session edit distances / 30",
                    scope="Preliminary offline single-writer comparison")
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print("Input integrity PASS\nSaved", out)


if __name__ == "__main__":
    main()
