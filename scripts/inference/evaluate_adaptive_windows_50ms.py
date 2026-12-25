import json
from pathlib import Path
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

sessions = [
    "ANN_NUM_03/20261224_102353",
    "ANN_NUM_04/20261225_011407",
    "ANN_NUM_05/20261224_224839"
]

channels = ["ax", "ay", "az", "gx", "gy", "gz"]

summary = []
details = []
source_hashes = {}

for session in sessions:
    folder = base / session
    stream = folder / "stream.csv"
    metadata = folder / "annotation_summary.json"
    events = folder / "sensor_events.csv"

    for path in [stream, metadata, events]:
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

    groups = np.split(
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

    target = str(meta["target"])

    for method, digits in outputs.items():
        output = "".join(digits)
        distance = edit_distance(target, output)

        summary.append({
            "session": session.split("/")[0],
            "method": method,
            "target": target,
            "output": output,
            "segments": len(segments),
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

print("\nCOMBINED CER (%)")
print(
    table.groupby("method")["CER_percent"]
    .mean().round(2).to_string()
)

out = (
    Path("results/continuous_50ms/adaptive_windows_v1")
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

out.mkdir(parents=True, exist_ok=False)

table.to_csv(out / "summary.csv", index=False)

pd.DataFrame(details).to_csv(
    out / "predictions.csv", index=False
)

manifest = {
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
