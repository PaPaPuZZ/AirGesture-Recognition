#!/usr/bin/env python3
"""Retrain the selected 40 ms numeric pipeline with targeted remediation data."""
from __future__ import annotations

import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

import train_numbers_board_pose_40ms_multisession as core

REPO_ROOT = Path(__file__).resolve().parents[2]
REMED_DIR = REPO_ROOT / "data/numbers/board_pose_study_40ms/remediation"
OLD_MODEL = REPO_ROOT / "models/mpu6050_numbers_40ms_multisession_best_model.pkl"
NEW_MODEL = REPO_ROOT / "models/mpu6050_numbers_40ms_remediated_model.pkl"
OUT = REPO_ROOT / "results/numbers/board_pose_study_40ms/multisession/remediation"
OUT.mkdir(parents=True, exist_ok=True)
EXPECTED = {
    "BOARD_FACE_UP": set("13678"),
    "BOARD_FACE_DOWN": set("35689"),
    "BOARD_FACE_VERTICAL": set("09"),
}


def load_remediation(sensor_columns: list[str]) -> pd.DataFrame:
    files = sorted(REMED_DIR.glob("*.csv"))
    if len(files) != 3:
        raise RuntimeError(f"Expected 3 remediation files, found {len(files)}")
    frames = []
    seen = set()
    for path in files:
        df = pd.read_csv(path)
        core.validate_protocol(df, path)
        pose_values = set(df["orientation_id"].astype(str).unique())
        if len(pose_values) != 1:
            raise RuntimeError(f"{path.name}: expected one pose")
        pose = next(iter(pose_values))
        if pose in seen or pose not in EXPECTED:
            raise RuntimeError(f"{path.name}: duplicate/unsupported pose {pose}")
        seen.add(pose)
        labels = df["actual"].map(core.normalize_label)
        if set(labels.unique()) != EXPECTED[pose]:
            raise RuntimeError(f"{path.name}: unexpected classes {sorted(labels.unique())}")
        for label in EXPECTED[pose]:
            if int((labels == label).sum()) != 10:
                raise RuntimeError(f"{path.name}: {label} must have 10 rows")
        cols = core.get_sensor_columns(df)
        if cols != sensor_columns:
            raise RuntimeError(f"{path.name}: sensor columns do not match base data")
        values = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"{path.name}: invalid sensor values")
        copied = df.copy()
        copied["actual"] = labels
        copied["session_round"] = 0
        copied["source_file"] = path.name
        frames.append(copied)
        print(f"Loaded remediation {path.name}: {len(df)} rows, pose={pose}")
    return pd.concat(frames, ignore_index=True, sort=False)


def balanced_indices(y: np.ndarray, poses: np.ndarray, seed: int) -> np.ndarray:
    """Oversample in memory so every pose/class pair has equal weight."""
    rng = np.random.default_rng(seed)
    groups = {}
    for idx, key in enumerate(zip(poses, y)):
        groups.setdefault(key, []).append(idx)
    target = max(len(indices) for indices in groups.values())
    selected = []
    for key in sorted(groups):
        indices = np.asarray(groups[key], dtype=int)
        selected.extend(indices.tolist())
        if len(indices) < target:
            selected.extend(rng.choice(indices, target - len(indices), replace=True).tolist())
    return rng.permutation(np.asarray(selected, dtype=int))


def predict(bundle: dict, X: np.ndarray, poses: np.ndarray) -> np.ndarray:
    if bundle["strategy"] == "shared":
        return np.asarray(bundle["model"].predict(X), dtype=str)
    out = np.empty(len(X), dtype=object)
    for pose in core.EXPECTED_POSES:
        mask = poses == pose
        out[mask] = bundle["pose_models"][pose].predict(X[mask])
    return np.asarray(out, dtype=str)


def fit(strategy: str, template, X, y, poses, seed: int) -> dict:
    idx = balanced_indices(y, poses, seed)
    fitted = core.fit_final_bundle(strategy, template, X[idx], y[idx], poses[idx])
    return {"strategy": strategy, **fitted}


def main() -> None:
    if not OLD_MODEL.exists():
        raise FileNotFoundError(OLD_MODEL)
    with open(OLD_MODEL, "rb") as handle:
        previous = pickle.load(handle)

    strategy = str(previous["strategy"])
    mode = str(previous["feature_mode"])
    model_name = str(previous["model_name"])
    template = core.build_models()[model_name]

    print("=" * 72)
    print("40 MS TARGETED REMEDIATION RETRAINING")
    print("=" * 72)
    print("Strategy:", strategy)
    print("Feature mode:", mode)
    print("Model family:", model_name)
    print("Previous round metrics:", previous.get("round_holdout_metrics"))

    base, base_recordings, base_y, base_poses, _, base_rounds = core.load_dataset()
    sensor_columns = core.get_sensor_columns(base)
    remediation = load_remediation(sensor_columns)

    remediation_values = remediation[sensor_columns].to_numpy(float)
    remediation_recordings = remediation_values.reshape(
        len(remediation), core.NUM_SAMPLES, core.NUM_CHANNELS
    )
    remediation_y = remediation["actual"].map(core.normalize_label).to_numpy(str)
    remediation_poses = remediation["orientation_id"].astype(str).to_numpy()

    all_recordings = np.concatenate([base_recordings, remediation_recordings])
    y = np.concatenate([base_y, remediation_y])
    poses = np.concatenate([base_poses, remediation_poses])
    X = np.vstack([core.extract_features(row, mode) for row in all_recordings])

    print("Base rows:", len(base))
    print("Remediation rows:", len(remediation))
    print("Total unique rows:", len(y))
    counts = pd.DataFrame({"pose": poses, "actual": y}).value_counts().rename("rows").reset_index()
    print(counts.to_string(index=False))
    counts.to_csv(OUT / "remediation_training_counts.csv", index=False)

    base_n = len(base_y)
    predictions = np.empty(base_n, dtype=object)
    directions = []

    for held_round in (1, 2):
        train_base = base_rounds != held_round
        test_base = base_rounds == held_round
        train_X = np.concatenate([X[:base_n][train_base], X[base_n:]])
        train_y = np.concatenate([base_y[train_base], remediation_y])
        train_poses = np.concatenate([base_poses[train_base], remediation_poses])
        bundle = fit(strategy, template, train_X, train_y, train_poses, 100 + held_round)
        fold_pred = predict(bundle, X[:base_n][test_base], base_poses[test_base])
        predictions[test_base] = fold_pred
        directions.append({
            "held_out_base_round": held_round,
            "train_base_rows": int(train_base.sum()),
            "train_remediation_rows": len(remediation),
            "test_rows": int(test_base.sum()),
            **core.score(base_y[test_base], fold_pred),
        })

    predictions = np.asarray(predictions, dtype=str)
    metrics = core.score(base_y, predictions)
    print("=" * 72)
    print("AUGMENTED ROUND-HOLDOUT DIAGNOSTIC")
    print("=" * 72)
    print(metrics)
    print(classification_report(base_y, predictions, labels=core.CLASSES, digits=4, zero_division=0))

    per_pose = []
    for pose in core.EXPECTED_POSES:
        mask = base_poses == pose
        per_pose.append({"pose": pose, "rows": int(mask.sum()), **core.score(base_y[mask], predictions[mask])})
    per_pose_df = pd.DataFrame(per_pose)
    directions_df = pd.DataFrame(directions)
    print("PER-POSE DIAGNOSTIC")
    print(per_pose_df.to_string(index=False))
    print("DIRECTION DIAGNOSTIC")
    print(directions_df.to_string(index=False))

    final_bundle = fit(strategy, template, X, y, poses, 42)
    saved = {
        **final_bundle,
        "model_name": model_name,
        "feature_mode": mode,
        "classes": core.CLASSES,
        "poses": core.EXPECTED_POSES,
        "protocol_id": core.PROTOCOL_ID,
        "sample_interval_ms": core.SAMPLE_INTERVAL_MS,
        "sampling_rate_hz": 1000.0 / core.SAMPLE_INTERVAL_MS,
        "window_seconds": core.WINDOW_SECONDS,
        "num_samples": core.NUM_SAMPLES,
        "num_channels": core.NUM_CHANNELS,
        "num_segments": core.NUM_SEGMENTS,
        "training_rows": len(y),
        "base_training_rows": len(base_y),
        "remediation_training_rows": len(remediation_y),
        "remediation_classes_by_pose": {k: sorted(v) for k, v in EXPECTED.items()},
        "previous_model_file": str(OLD_MODEL),
        "previous_round_holdout_metrics": previous.get("round_holdout_metrics"),
        "augmented_round_holdout_diagnostic": metrics,
        "balancing": "in-memory oversampling to equal pose/class counts",
    }
    with open(NEW_MODEL, "wb") as handle:
        pickle.dump(saved, handle)

    pred_df = base[["actual", "orientation_id", "session_id", "session_round", "participant_id", "trial_number", "source_file"]].copy()
    pred_df["prediction"] = predictions
    pred_df["correct"] = base_y == predictions
    pred_df.to_csv(OUT / "remediation_round_holdout_predictions.csv", index=False)
    pd.DataFrame(
        confusion_matrix(base_y, predictions, labels=core.CLASSES),
        index=[f"actual_{x}" for x in core.CLASSES],
        columns=[f"pred_{x}" for x in core.CLASSES],
    ).to_csv(OUT / "remediation_round_holdout_confusion_matrix.csv")
    per_pose_df.to_csv(OUT / "remediation_round_holdout_per_pose.csv", index=False)
    directions_df.to_csv(OUT / "remediation_round_holdout_directions.csv", index=False)

    summary = [
        "40 MS TARGETED REMEDIATION SUMMARY\n",
        "=" * 60 + "\n",
        f"Strategy: {strategy}\nFeature mode: {mode}\nModel: {model_name}\n",
        f"Base rows: {len(base_y)}\nRemediation rows: {len(remediation_y)}\n",
        f"Diagnostic metrics: {metrics}\n\n",
        "PER-POSE\n", per_pose_df.to_string(index=False),
        "\n\nDIRECTIONS\n", directions_df.to_string(index=False),
        "\n\nFresh certification is still required. Historical certification data were not loaded.\n",
    ]
    (OUT / "remediation_training_summary.txt").write_text("".join(summary))
    print("Saved model:", NEW_MODEL)
    print("Saved results:", OUT)
    print("Historical certification data were NOT loaded.")


if __name__ == "__main__":
    main()
