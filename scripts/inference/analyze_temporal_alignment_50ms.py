
from pathlib import Path
from datetime import datetime
import json

import numpy as np
import pandas as pd

from ensemble_50ms import GestureEnsemble
from recognize_continuous_numbers_50ms import (
    ROOT,
    OPTIMIZATION,
    sha256,
    require,
    validate_frozen_model
)

CANDIDATES = [
    "candidate_01",
    "candidate_03"
]

CHANNELS = [
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

WINDOW = 80
STEP = 5


def main():

    config_path, protected = (
        validate_frozen_model()
    )

    manifest_path = (
        OPTIMIZATION / "manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text()
    )

    source = ROOT / manifest["source"]

    require(
        sha256(source) ==
        manifest["source_sha256"],
        "Source hash mismatch"
    )

    protected[source] = sha256(source)
    protected[manifest_path] = sha256(manifest_path)

    df = pd.read_csv(source)

    X = df[CHANNELS].to_numpy(dtype=float)

    require(
        np.isfinite(X).all(),
        "Nonfinite sensor readings"
    )

    require(
        not np.any(
            np.all(X[:, :3] == 0, axis=1)
        ),
        "Zero acceleration detected"
    )

    require(
        np.all(np.diff(df["sample"]) == 1),
        "Sample index discontinuity"
    )

    dt = np.diff(df["t_ms"].to_numpy())

    require(
        np.all((dt >= 45) & (dt <= 55)),
        "Unexpected sampling interval"
    )

    t = (
        df["t_ms"].to_numpy()
        - df["t_ms"].iloc[0]
    ) / 1000.0

    model = GestureEnsemble(config_path)

    print("CONTINUOUS DATA INTEGRITY: PASS")
    print("FROZEN ENSEMBLE LOADED")

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    out = (
        ROOT / "results"
        / "continuous_50ms"
        / "temporal_alignment_v1"
        / stamp
    )

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    all_summary = []

    for candidate in CANDIDATES:

        path = (
            OPTIMIZATION / candidate
            / "optimized_windows.csv"
        )

        protected[path] = sha256(path)

        table = pd.read_csv(path)

        table = table.sort_values(
            "segment"
        ).reset_index(drop=True)

        starts = [
            int(np.argmin(
                np.abs(t - float(v))
            ))
            for v in table["gesture_start_s"]
        ]

        ends = [
            int(np.argmin(
                np.abs(t - float(v))
            ))
            for v in table["gesture_end_s"]
        ]

        for i in range(len(table)):

            require(
                starts[i] <= ends[i],
                "Invalid gesture boundary"
            )

            if i > 0:
                require(
                    starts[i] > ends[i-1],
                    "Overlapping detected segments"
                )

        details = []
        summary = []

        print("\nCANDIDATE:", candidate)
        print("=" * 70)

        for i, row in table.iterrows():

            sid = int(row["segment"])

            if row["status"] == "REJECTED":

                summary.append({
                    "segment": sid,
                    "status": "REJECTED",
                    "windows_tested": 0
                })

                continue

            start = starts[i]
            end = ends[i]

            previous_end = (
                ends[i-1] if i > 0 else -1
            )

            next_start = (
                starts[i+1]
                if i + 1 < len(table)
                else len(X)
            )

            low = max(
                0,
                previous_end + 1,
                end - WINDOW + 1
            )

            high = min(
                start,
                next_start - WINDOW,
                len(X) - WINDOW
            )

            original = int(
                row["selected_left"]
            )

            require(
                low <= original <= high,
                f"Segment {sid}: original window "
                "violates isolation constraints"
            )

            positions = sorted(set(
                list(range(
                    low, high + 1, STEP
                ))
                + [low, high, original]
            ))

            predictions = []

            for left in positions:

                right = left + WINDOW

                recording = X[left:right]

                require(
                    recording.shape == (80, 6),
                    "Unexpected window shape"
                )

                result = model.predict(recording)

                record = {
                    "segment": sid,
                    "window_start_s": float(t[left]),
                    "offset_ms": int(
                        (left - original) * 50
                    ),
                    "original_window":
                        left == original,
                    "prediction":
                        str(result["prediction"]),
                    "score": float(result["score"]),
                    "margin": float(result["margin"]),
                    "rf_prediction":
                        result.get("rf_prediction", ""),
                    "cnn_prediction":
                        result.get("cnn_prediction", ""),
                    "dtw_prediction":
                        result.get("dtw_prediction", ""),
                    "top_3": json.dumps(
                        result["top_3"]
                    )
                }

                predictions.append(record)
                details.append(record)

            p = pd.DataFrame(predictions)

            baseline = p.loc[
                p["original_window"]
            ].iloc[0]

            best = p.sort_values(
                ["score", "margin"],
                ascending=False
            ).iloc[0]

            counts = p["prediction"].value_counts()

            agreement = float(
                (p["prediction"]
                 == baseline["prediction"]).mean()
            )

            summary.append({
                "segment": sid,
                "status": "ANALYZED",
                "windows_tested": len(p),
                "original_prediction":
                    baseline["prediction"],
                "original_score":
                    baseline["score"],
                "highest_score_prediction":
                    best["prediction"],
                "highest_score":
                    best["score"],
                "highest_score_offset_ms":
                    best["offset_ms"],
                "prediction_agreement_percent":
                    100 * agreement,
                "distinct_predictions":
                    len(counts),
                "prediction_counts":
                    json.dumps({
                        str(k): int(v)
                        for k, v in counts.items()
                    })
            })

        detail_table = pd.DataFrame(details)
        summary_table = pd.DataFrame(summary)

        folder = out / candidate
        folder.mkdir()

        detail_table.to_csv(
            folder / "window_predictions.csv",
            index=False
        )

        summary_table.to_csv(
            folder / "alignment_summary.csv",
            index=False
        )

        print(
            summary_table.round(4)
            .to_string(index=False)
        )

        analyzed = summary_table[
            summary_table["status"] == "ANALYZED"
        ]

        row_summary = {
            "candidate": candidate,
            "segments_analyzed": len(analyzed),
            "windows_tested": len(detail_table),
            "stable_segments": int(
                (analyzed["distinct_predictions"]
                 == 1).sum()
            ),
            "sensitive_segments": int(
                (analyzed["distinct_predictions"]
                 > 1).sum()
            ),
            "mean_prediction_agreement_percent":
                float(
                    analyzed[
                        "prediction_agreement_percent"
                    ].mean()
                ),
            "highest_score_output":
                "".join(
                    analyzed[
                        "highest_score_prediction"
                    ].astype(str)
                ),
            "original_output":
                "".join(
                    analyzed[
                        "original_prediction"
                    ].astype(str)
                )
        }

        all_summary.append(row_summary)

    final = pd.DataFrame(all_summary)

    final.to_csv(
        out / "temporal_alignment_summary.csv",
        index=False
    )

    experiment_manifest = {
        "source": str(source.relative_to(ROOT)),
        "window_samples": WINDOW,
        "step_samples": STEP,
        "nominal_step_ms": STEP * 50,
        "candidate_configurations": CANDIDATES,
        "ground_truth_used_for_window_selection":
            False,
        "highest_score_output_is_diagnostic":
            True,
        "gesture_boundaries_verified": False,
        "formal_evaluation_approved": False,
        "protected_hashes": {
            str(path.relative_to(ROOT)): digest
            for path, digest in protected.items()
        }
    }

    (out / "manifest.json").write_text(
        json.dumps(
            experiment_manifest,
            indent=2
        )
    )

    for path, expected in protected.items():

        require(
            sha256(path) == expected,
            f"Protected file changed: {path}"
        )

    print("\nTEMPORAL ALIGNMENT SUMMARY")
    print("=" * 70)

    print(
        final.round(4).to_string(index=False)
    )

    print("\nFROZEN MODEL INTEGRITY: PASS")
    print("SOURCE DATA INTEGRITY: PASS")
    print("Saved:", out.resolve())
    print("Original datasets NOT modified.")
    print("Original models NOT modified.")
    print("TEMPORAL ALIGNMENT ANALYSIS: COMPLETE")


if __name__ == "__main__":
    main()
