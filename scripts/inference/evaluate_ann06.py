"""Run from the AirGesture-Recognition root with the airgesture_cnn environment."""
import sys
from pathlib import Path
if not (Path.cwd() / 'scripts/inference/ensemble_50ms.py').is_file():
    sys.exit('Run from the AirGesture-Recognition project root.')
if not __debug__:
    sys.exit('Run without -O to keep validation enabled.')
sys.path.insert(0, str(Path.cwd() / 'scripts/inference'))
CUTOFF = 0.33
import json
from datetime import datetime

import numpy as np
import pandas as pd

from ensemble_50ms import GestureEnsemble
from recognize_continuous_numbers_50ms import (
    validate_frozen_model, edit_distance, sha256
)

config, protected = validate_frozen_model()
model = GestureEnsemble(config)

base = Path("data/continuous_50ms_annotated_v1")

sessions = ["ANN_NUM_06/20261225_231400"]

channels = ["ax", "ay", "az", "gx", "gy", "gz"]

summary = []
details = []
source_hashes = {}

for session in sessions:
    folder = base / session
    stream = folder / "stream.csv"
    metadata = folder / "annotation_summary.json"
    events = folder / "sensor_events.csv"

    for path in [stream, metadata, events, folder / "annotations.csv"]:
        source_hashes[path] = sha256(path)

    meta = json.loads(metadata.read_text())

    assert meta["stream_validation_pass"]
    assert meta["annotation_validation_pass"]
    assert pd.read_csv(events).empty

    df = pd.read_csv(stream)
    X = df[channels].to_numpy(float)
    t = df["host_seconds"].to_numpy(float)

    assert len(X) >= 80
    assert np.isfinite(X).all()
    assert np.all(np.diff(df["sample"]) == 1)

    gravity = np.median(
        np.linalg.norm(X[:, :3], axis=1)
    )

    a = pd.Series(
        np.abs(np.linalg.norm(X[:, :3], axis=1) - gravity)
    ).rolling(5, min_periods=1).mean().to_numpy()

    g = pd.Series(
        np.linalg.norm(X[:, 3:], axis=1)
    ).rolling(5, min_periods=1).mean().to_numpy()

    hits = np.flatnonzero(
        (a >= 0.35) | (g >= 0.25)
    )

    groups = [] if not len(hits) else np.split(
        hits,
        np.where(np.diff(hits) > 29)[0] + 1
    )

    segments = [
        (q[0], q[-1])
        for q in groups
        if len(q) >= 5 and q[-1] - q[0] + 1 >= 20
    ]

    outputs = {
        "start": [],
        "center": [],
        "adaptive_score": [],
        "adaptive_margin": []
    }

    for i, (s, e) in enumerate(segments, 1):

        def clip(left):
            return int(np.clip(left, 0, len(X) - 80))

        start = clip(s - 5)
        center = clip((s + e - 79) // 2)
        end = clip(e - 79)

        candidates = sorted({
            clip(left)
            for anchor in [start, center, end]
            for left in [anchor - 10, anchor, anchor + 10]
        })

        results = {
            left: model.predict(X[left:left + 80])
            for left in candidates
        }

        selected = {
            "start": start,
            "center": center,
            "adaptive_score": max(
                candidates,
                key=lambda j: results[j]["score"]
            ),
            "adaptive_margin": max(
                candidates,
                key=lambda j: results[j]["margin"]
            )
        }

        for method, left in selected.items():
            r = results[left]
            digit = str(r["prediction"])
            outputs[method].append(digit)

            details.append({
                "session": session,
                "segment": i,
                "method": method,
                "segment_start": t[s],
                "segment_end": t[e],
                "window_start": t[left],
                "window_end": t[left + 79],
                "prediction": digit,
                "score": r["score"],
                "margin": r["margin"],
                "rf": r["rf_prediction"],
                "cnn": r["cnn_prediction"],
                "dtw": r["dtw_prediction"]
            })

    # Score the automatic output before using the human timing reference.
    target = str(meta["target"])
    assert target == "1716357821", "Unexpected target"
    ann = pd.read_csv(folder / 'annotations.csv', dtype={'label':str})
    assert ''.join(ann.label) == target
    assert np.isfinite(t).all() and np.all(np.diff(t)>0)
    auto = [r for r in details if r["method"] == "adaptive_score"]
    outputs["score_ge_033"] = []
    for r in auto:
        score = float(r["score"])
        if not np.isfinite(score):
            raise ValueError("Nonfinite model score")
        r["kept"] = score >= CUTOFF
        if r["kept"]:
            outputs["score_ge_033"].append(r["prediction"])
        hits_ann = ann[(ann.start_host_seconds < r["segment_end"]) &
                       (ann.end_host_seconds > r["segment_start"])]
        r["overlap_id"] = ",".join(map(str, hits_ann.gesture_id)) or "-"
        r["labels"] = ",".join(hits_ann.label) or "-"
    print("\nAUTOMATIC SEGMENTS (overlap is diagnostic only)")
    for r in auto:
        print(f"{r['segment']:2d}  {r['segment_start']:6.2f}-{r['segment_end']:6.2f}s  "
              f"ID={r['overlap_id']} label={r['labels']} pred={r['prediction']} "
              f"score={r['score']:.7f} {'KEEP' if r['kept'] else 'REJECT'}")
    reference = []
    print("\nMANUAL START DIAGNOSTIC")
    for a in ann.itertuples():
        left = int(np.searchsorted(t, a.start_host_seconds))
        if left+80 > len(X):
            raise ValueError("Incomplete manual window")
        m = model.predict(X[left:left+80])
        reference.append(dict(gesture_id=a.gesture_id,label=a.label,
            window_start=t[left],window_end=t[left+79],prediction=str(m['prediction']),
            score=m['score'],rf=m['rf_prediction'],cnn=m['cnn_prediction'],dtw=m['dtw_prediction']))
    print(pd.DataFrame(reference).round(4).to_string(index=False))
    outputs["manual_start_diagnostic"] = [r["prediction"] for r in reference]

    for method, digits in outputs.items():
        output = "".join(digits)
        distance = edit_distance(target, output)

        summary.append({
            "session": session.split("/")[0],
            "method": method,
            "target": target,
            "output": output,
            "emitted": len(output),
            "edit_distance": distance,
            "CER_percent": 100 * distance / len(target)
        })

    print("Completed:", session, flush=True)

validate_frozen_model()

for path, digest in source_hashes.items():
    assert sha256(path) == digest

table = pd.DataFrame(summary)

print("\nADAPTIVE WINDOW RESULTS")
print(table.to_string(index=False))

out = (
    Path("results/continuous_50ms/confidence_033_v1")
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

out.mkdir(parents=True, exist_ok=False)

table.to_csv(out / "summary.csv", index=False)

pd.DataFrame(details).to_csv(
    out / "predictions.csv", index=False
)

pd.DataFrame(reference).to_csv(out / 'manual_start.csv', index=False)
pd.DataFrame(auto, columns=['segment','segment_start','segment_end','window_start','window_end',
    'prediction','score','margin','kept','overlap_id','labels','rf','cnn','dtw']).to_csv(out/'decisions.csv',index=False)
manifest = {
    "cutoff_inclusive": CUTOFF,
    "evaluator_sha256": sha256(Path(__file__)),
    "sessions": sessions,
    "acceleration_threshold": 0.35,
    "gyroscope_threshold": 0.25,
    "smoothing_samples": 5,
    "gap_samples": 28,
    "minimum_active_samples": 5,
    "minimum_segment_samples": 20,
    "window_samples": 80,
    "candidate_offsets": [-10, 0, 10],
    "gravity_reference": "whole_recording_median",
    "formal_evaluation_approved": False,
    "frozen_weights": model.weights.tolist(),
    "source_hashes": {
        str(p): h for p, h in source_hashes.items()
    }
}

(out / "manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print("\nSOURCE INTEGRITY: PASS")
print("Saved:", out)
print("ADAPTIVE WINDOW EVALUATION COMPLETE")

