
from pathlib import Path
from datetime import datetime
import hashlib
import json
import time

import numpy as np
import pandas as pd

from ensemble_50ms import GestureEnsemble

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = (
    ROOT / "results" / "numbers"
    / "board_pose_study_50ms_4s"
    / "frozen_ensemble_v1"
    / "manifest.json"
)

OPTIMIZATION = (
    ROOT / "results" / "continuous_50ms"
    / "window_optimization_v1"
    / "20261222_000952_661289"
)

ENGINE = (
    ROOT / "scripts" / "inference"
    / "ensemble_50ms.py"
)

CANDIDATES = [
    "candidate_01",
    "candidate_02",
    "candidate_03"
]

TARGET = "0123456789"


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def edit_distance(a, b):

    previous = list(range(len(b) + 1))

    for i, x in enumerate(a, 1):

        current = [i]

        for j, y in enumerate(b, 1):

            current.append(min(
                current[j-1] + 1,
                previous[j] + 1,
                previous[j-1] + (x != y)
            ))

        previous = current

    return previous[-1]


def validate_frozen_model():

    manifest = json.loads(
        MANIFEST.read_text()
    )

    require(
        manifest["task"] == "numbers",
        "Incorrect frozen task"
    )

    require(
        manifest["classes"] == list(TARGET),
        "Unexpected numerical classes"
    )

    require(
        manifest["specialist_enabled"] is False,
        "Specialist configuration changed"
    )

    protected = {
        MANIFEST: sha256(MANIFEST),
        ENGINE: manifest["inference_code_hash"],
        ROOT / manifest["source_config"]:
            manifest["source_config_hash"]
    }

    for group in [
        "model_hashes",
        "training_hashes",
        "development_test_hashes"
    ]:

        for path, expected in manifest[group].items():

            protected[ROOT / path] = expected

    for path, expected in protected.items():

        require(
            path.is_file(),
            f"Missing frozen file: {path}"
        )

        require(
            sha256(path) == expected,
            f"Hash mismatch: {path}"
        )

    config_path = (
        ROOT / manifest["source_config"]
    )

    config = json.loads(
        config_path.read_text()
    )

    weights = [
        config["RF_weight"],
        config["CNN_weight"],
        config["DTW_weight"]
    ]

    require(
        np.allclose(weights, manifest["weights"]),
        "Frozen weight mismatch"
    )

    configured_models = {
        (ROOT / config[key]).resolve()
        for key in [
            "RF_model",
            "CNN_model",
            "DTW_model"
        ]
    }

    frozen_models = {
        (ROOT / path).resolve()
        for path in manifest["model_hashes"]
    }

    require(
        configured_models == frozen_models,
        "Configured model paths differ from manifest"
    )

    print("FROZEN MODEL INTEGRITY: PASS")
    print("Frozen weights:", weights)
    print("Verified files:", len(protected))

    return config_path, protected


def main():

    config_path, protected = (
        validate_frozen_model()
    )

    opt_manifest = json.loads(
        (OPTIMIZATION / "manifest.json").read_text()
    )

    source = ROOT / opt_manifest["source"]

    require(
        sha256(source) ==
        opt_manifest["source_sha256"],
        "Continuous source hash mismatch"
    )

    protected[source] = sha256(source)

    protected[OPTIMIZATION / "manifest.json"] = (
        sha256(OPTIMIZATION / "manifest.json")
    )

    raw = pd.read_csv(source)

    channels = [
        "ax", "ay", "az",
        "gx", "gy", "gz"
    ]

    raw_X = raw[channels].to_numpy(dtype=float)

    require(
        np.all(np.diff(raw["sample"]) == 1),
        "Sample index discontinuity"
    )

    require(
        np.all(
            (np.diff(raw["t_ms"]) >= 45)
            & (np.diff(raw["t_ms"]) <= 55)
        ),
        "Unexpected sampling interval"
    )

    print("CONTINUOUS DATA INTEGRITY: PASS")

    model = GestureEnsemble(config_path)

    print("FROZEN ENSEMBLE LOADED")

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    out = (
        ROOT / "results"
        / "continuous_50ms"
        / "automatic_numbers_v1"
        / stamp
    )

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    summary = []

    for candidate in CANDIDATES:

        folder = OPTIMIZATION / candidate

        csv_path = (
            folder / "optimized_windows.csv"
        )

        npz_path = (
            folder / "optimized_windows.npz"
        )

        for path in [csv_path, npz_path]:

            protected[path] = sha256(path)

        table = pd.read_csv(csv_path)

        with np.load(
            npz_path,
            allow_pickle=False
        ) as bundle:

            windows = bundle["X"]
            ids = bundle["segment_ids"]

        require(
            windows.shape == (len(ids), 80, 6),
            f"{candidate}: invalid window shape"
        )

        require(
            len(set(ids.tolist())) == len(ids),
            "Duplicate segment IDs"
        )

        accepted_ids = set(
            table.loc[
                table["status"].isin(
                    ["ORIGINAL", "SHIFTED"]
                ),
                "segment"
            ].astype(int)
        )

        require(
            accepted_ids == set(ids.tolist()),
            "Window and segment ID mismatch"
        )

        lookup = {
            int(sid): window
            for sid, window in zip(ids, windows)
        }

        records = []
        output = []
        marked_output = []
        latencies = []

        print("\nCANDIDATE:", candidate)
        print("=" * 70)

        for _, row in table.sort_values(
            "segment"
        ).iterrows():

            sid = int(row["segment"])

            record = {
                "segment": sid,
                "start_s": row["gesture_start_s"],
                "end_s": row["gesture_end_s"],
                "window_status": row["status"]
            }

            if sid not in lookup:

                record.update({
                    "prediction": "",
                    "score": None,
                    "margin": None,
                    "status": "NO_WINDOW"
                })

                marked_output.append("?")

                records.append(record)

                continue

            X = lookup[sid]

            left = int(row["selected_left"])
            right = int(row["selected_right"])

            require(
                0 <= left < right <= len(raw_X)
                and right - left == 80,
                "Invalid source window bounds"
            )

            require(
                np.array_equal(
                    X,
                    raw_X[left:right]
                ),
                "Window differs from original sensor data"
            )

            started = time.perf_counter()

            result = model.predict(X)

            inference_ms = (
                time.perf_counter() - started
            ) * 1000

            prediction = str(
                result["prediction"]
            )

            score = float(result["score"])
            margin = float(result["margin"])

            require(
                prediction in TARGET,
                "Unexpected predicted class"
            )

            uncertain = (
                score < 0.45
                or margin < 0.15
            )

            record.update({
                "prediction": prediction,
                "score": score,
                "margin": margin,
                "top_3": json.dumps(
                    result["top_3"]
                ),
                "rf_prediction":
                    result.get("rf_prediction", ""),
                "cnn_prediction":
                    result.get("cnn_prediction", ""),
                "dtw_prediction":
                    result.get("dtw_prediction", ""),
                "inference_ms": inference_ms,
                "status":
                    "UNCERTAIN"
                    if uncertain
                    else "PREDICTED"
            })

            output.append(prediction)
            marked_output.append(prediction)
            latencies.append(inference_ms)

            records.append(record)

        predictions = pd.DataFrame(records)

        candidate_out = out / candidate
        candidate_out.mkdir()

        predictions.to_csv(
            candidate_out / "predictions.csv",
            index=False
        )

        print(
            predictions[[
                "segment",
                "start_s",
                "end_s",
                "window_status",
                "prediction",
                "score",
                "margin",
                "status"
            ]].round(4).to_string(index=False)
        )

        sequence = "".join(output)
        marked_sequence = "".join(marked_output)

        distance = edit_distance(
            TARGET, sequence
        )

        cer = distance / len(TARGET)

        result_summary = {
            "candidate": candidate,
            "target": TARGET,
            "detected_segments": len(table),
            "classified_windows": len(windows),
            "rejected_windows":
                len(table) - len(windows),
            "uncertain_predictions": int(
                (predictions["status"]
                 == "UNCERTAIN").sum()
            ),
            "automatic_output": sequence,
            "output_with_rejections":
                marked_sequence,
            "exact_match": sequence == TARGET,
            "exploratory_edit_distance": distance,
            "exploratory_CER_percent":
                round(cer * 100, 2),
            "median_inference_ms":
                float(np.median(latencies))
                if latencies else None,
            "p95_inference_ms":
                float(np.percentile(latencies, 95))
                if latencies else None
        }

        (candidate_out / "summary.json").write_text(
            json.dumps(result_summary, indent=2)
        )

        print("\nTarget:", TARGET)
        print("Automatic output:", sequence)
        print(
            "Including rejected windows:",
            marked_sequence
        )
        print("Exploratory CER:", cer * 100, "%")

        summary.append(result_summary)

    final = pd.DataFrame(summary)

    final.to_csv(
        out / "automatic_recognition_summary.csv",
        index=False
    )

    experiment_manifest = {
        "task": "numbers",
        "target": TARGET,
        "frozen_manifest":
            str(MANIFEST.relative_to(ROOT)),
        "optimization":
            str(OPTIMIZATION.relative_to(ROOT)),
        "score_threshold": 0.45,
        "margin_threshold": 0.15,
        "thresholds_provisional": True,
        "automatic_correction": False,
        "manual_correction": False,
        "gesture_boundaries_verified": False,
        "formal_evaluation_approved": False,
        "protected_hashes": {
            str(path.relative_to(ROOT)): digest
            for path, digest in protected.items()
        }
    }

    (out / "manifest.json").write_text(
        json.dumps(experiment_manifest, indent=2)
    )

    for path, expected in protected.items():

        require(
            sha256(path) == expected,
            f"Protected file modified: {path}"
        )

    print("\nAUTOMATIC NUMERICAL RECOGNITION SUMMARY")
    print("=" * 70)

    print(
        final[[
            "candidate",
            "classified_windows",
            "rejected_windows",
            "uncertain_predictions",
            "automatic_output",
            "exploratory_CER_percent"
        ]].to_string(index=False)
    )

    print("\nFROZEN MODEL INTEGRITY: PASS")
    print("SOURCE DATA INTEGRITY: PASS")
    print("Saved:", out.resolve())
    print("Original models and datasets NOT modified.")
    print("AUTOMATIC NUMERICAL RECOGNITION: COMPLETE")


if __name__ == "__main__":
    main()
