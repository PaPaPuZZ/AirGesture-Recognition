#!/usr/bin/env python3
"""
TRAIN A-Z RECOGNITION FOR THE FIXED VERTICAL MPU6050 PEN MOUNT

This script intentionally uses only 40 ms / 4 s A-Z datasets collected with:
    orientation_id == BOARD_FACE_VERTICAL

Primary evaluation:
    leave-one-session-out prediction. With two sessions this is equivalent to:
      - train Session 01, test Session 02
      - train Session 02, test Session 01

Random stratified cross-validation is reported only as a reference.
Certification files are never loaded.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "letters" / "board_pose_study_40ms"
RESULTS_DIR = (
    REPO_ROOT
    / "results"
    / "letters"
    / "board_pose_study_40ms"
    / "vertical_multisession"
)
MODELS_DIR = REPO_ROOT / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODELS_DIR / "mpu6050_letters_40ms_vertical_multisession_best_model.pkl"
COMPARISON_FILE = RESULTS_DIR / "letters_40ms_vertical_model_comparison.csv"
PREDICTIONS_FILE = RESULTS_DIR / "letters_40ms_vertical_session_holdout_predictions.csv"
CONFUSION_FILE = RESULTS_DIR / "letters_40ms_vertical_session_holdout_confusion_matrix.csv"
DIRECTIONS_FILE = RESULTS_DIR / "letters_40ms_vertical_session_directions.csv"
SUMMARY_FILE = RESULTS_DIR / "letters_40ms_vertical_training_summary.txt"

NUM_SAMPLES = 100
NUM_CHANNELS = 6
NUM_SEGMENTS = 4
SAMPLE_INTERVAL_MS = 40
WINDOW_SECONDS = 4.0
PROTOCOL_ID = "MPU6050_100X6_40MS_4S"
VERTICAL_POSE = "BOARD_FACE_VERTICAL"
RANDOM_STATE = 42
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

FEATURE_MODES = [
    "raw_axis_216",
    "magnitude_72",
    "raw_plus_magnitude_288",
]


def normalize_label(value: object) -> str:
    return str(value).strip().upper()


def get_sensor_columns(df: pd.DataFrame) -> list[str]:
    columns = [column for column in df.columns if column.startswith("value_")]

    def key(column: str) -> tuple[int, int]:
        sample, channel = column.replace("value_", "").split("_")
        return int(sample), int(channel)

    return sorted(columns, key=key)


def segment_statistics(signal: np.ndarray) -> list[float]:
    signal = np.asarray(signal, dtype=float)
    delta = np.diff(signal)
    return [
        float(np.mean(signal)),
        float(np.std(signal)),
        float(np.min(signal)),
        float(np.max(signal)),
        float(np.ptp(signal)),
        float(np.sqrt(np.mean(signal**2))),
        float(np.mean(np.abs(delta))),
        float(np.max(np.abs(delta))),
        float(np.sum(np.abs(delta))),
    ]


def extract_raw(recording: np.ndarray) -> np.ndarray:
    features: list[float] = []
    for segment in np.array_split(recording, NUM_SEGMENTS, axis=0):
        for channel in range(NUM_CHANNELS):
            features.extend(segment_statistics(segment[:, channel]))
    result = np.asarray(features, dtype=float)
    if result.shape != (216,):
        raise RuntimeError(f"Expected 216 raw-axis features, got {result.shape}")
    return result


def extract_magnitude(recording: np.ndarray) -> np.ndarray:
    magnitude_recording = np.column_stack(
        [
            np.linalg.norm(recording[:, 0:3], axis=1),
            np.linalg.norm(recording[:, 3:6], axis=1),
        ]
    )
    features: list[float] = []
    for segment in np.array_split(magnitude_recording, NUM_SEGMENTS, axis=0):
        for channel in range(2):
            features.extend(segment_statistics(segment[:, channel]))
    result = np.asarray(features, dtype=float)
    if result.shape != (72,):
        raise RuntimeError(f"Expected 72 magnitude features, got {result.shape}")
    return result


def extract_features(recording: np.ndarray, mode: str) -> np.ndarray:
    raw = extract_raw(recording)
    magnitude = extract_magnitude(recording)
    if mode == "raw_axis_216":
        return raw
    if mode == "magnitude_72":
        return magnitude
    if mode == "raw_plus_magnitude_288":
        return np.concatenate([raw, magnitude])
    raise ValueError(f"Unsupported feature mode: {mode}")


def build_models():
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=15000,
                        C=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "RBF SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        C=10.0,
                        gamma="scale",
                        probability=False,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=1600,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def score(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "macro_f1": float(
            f1_score(actual, predicted, average="macro", zero_division=0)
        ),
    }


def validate_protocol(df: pd.DataFrame, path: Path) -> None:
    required = [
        "actual",
        "orientation_id",
        "session_id",
        "participant_id",
        "protocol_id",
        "sample_interval_ms",
        "window_seconds",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise RuntimeError(f"{path.name}: missing metadata columns {missing}")

    protocols = set(df["protocol_id"].astype(str).unique())
    if protocols != {PROTOCOL_ID}:
        raise RuntimeError(f"{path.name}: expected {PROTOCOL_ID}, got {protocols}")

    intervals = set(
        pd.to_numeric(df["sample_interval_ms"], errors="coerce").dropna().tolist()
    )
    windows = set(
        pd.to_numeric(df["window_seconds"], errors="coerce").dropna().tolist()
    )
    if intervals != {SAMPLE_INTERVAL_MS} or windows != {WINDOW_SECONDS}:
        raise RuntimeError(
            f"{path.name}: expected 40 ms / 4.0 s, got {intervals} / {windows}"
        )


def load_dataset():
    files = sorted(DATA_DIR.glob("letters_A_Z_40ms_*.csv"))
    if not files:
        raise RuntimeError(f"No 40 ms A-Z CSV files found in {DATA_DIR}")

    frames: list[pd.DataFrame] = []
    reference_columns: list[str] | None = None

    for path in files:
        df = pd.read_csv(path)
        validate_protocol(df, path)

        poses = set(df["orientation_id"].astype(str).unique())
        if poses != {VERTICAL_POSE}:
            print(f"SKIP non-vertical file: {path.name} poses={poses}")
            continue

        sessions = set(df["session_id"].astype(str).unique())
        if len(sessions) != 1:
            raise RuntimeError(f"{path.name}: expected one session, found {sessions}")
        session = next(iter(sessions))

        labels = df["actual"].map(normalize_label)
        unexpected = sorted(set(labels) - set(LETTERS))
        if unexpected:
            raise RuntimeError(f"{path.name}: unexpected labels {unexpected}")

        if len(df) != 130:
            raise RuntimeError(f"{path.name}: expected 130 rows, found {len(df)}")
        for letter in LETTERS:
            count = int((labels == letter).sum())
            if count != 5:
                raise RuntimeError(
                    f"{path.name}: letter {letter} expected 5 rows, found {count}"
                )

        columns = get_sensor_columns(df)
        if len(columns) != NUM_SAMPLES * NUM_CHANNELS:
            raise RuntimeError(
                f"{path.name}: expected 600 sensor columns, found {len(columns)}"
            )
        if reference_columns is not None and columns != reference_columns:
            raise RuntimeError(f"{path.name}: sensor-column order mismatch")
        reference_columns = columns

        numeric = df[columns].apply(pd.to_numeric, errors="coerce")
        values = numeric.to_numpy(dtype=float)
        if int(numeric.isna().sum().sum()) != 0 or not np.all(np.isfinite(values)):
            raise RuntimeError(f"{path.name}: invalid sensor values")
        if int(pd.DataFrame(values).duplicated().sum()) != 0:
            raise RuntimeError(f"{path.name}: exact duplicate recordings")

        copied = df.copy()
        copied["actual"] = labels
        copied["source_file"] = path.name
        frames.append(copied)
        print(f"Loaded {path.name}: rows={len(df)}, session={session}")

    if len(frames) < 2:
        raise RuntimeError(
            "At least two complete vertical A-Z sessions are required. "
            f"Found {len(frames)}."
        )

    combined = pd.concat(frames, ignore_index=True, sort=False)
    sensor_columns = get_sensor_columns(combined)
    values = combined[sensor_columns].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)
    duplicates = int(pd.DataFrame(values).duplicated().sum())
    if duplicates:
        raise RuntimeError(f"Exact duplicates across sessions: {duplicates}")

    y = combined["actual"].map(normalize_label).to_numpy(dtype=str)
    session_groups = combined["session_id"].astype(str).to_numpy()
    recordings = values.reshape(len(combined), NUM_SAMPLES, NUM_CHANNELS)

    session_table = (
        combined[["participant_id", "session_id", "orientation_id"]]
        .drop_duplicates()
        .sort_values(["participant_id", "session_id"])
    )

    print()
    print("=" * 72)
    print("VERTICAL A-Z MULTISESSION DATASET VALIDATION")
    print("=" * 72)
    print("Rows:", len(combined))
    print("Sessions:", session_table.shape[0])
    print(session_table.to_string(index=False))
    print("Class counts:")
    print(pd.Series(y, name="actual").value_counts().sort_index())
    print("Exact duplicates:", duplicates)

    return combined, recordings, y, session_groups


def main() -> None:
    print("=" * 72)
    print("40 MS VERTICAL A-Z MULTISESSION TRAINING")
    print("=" * 72)

    df, recordings, y, session_groups = load_dataset()

    min_count = int(pd.Series(y).value_counts().min())
    random_cv = StratifiedKFold(
        n_splits=min(5, min_count),
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    session_cv = LeaveOneGroupOut()

    rows = []
    prediction_cache = {}
    feature_cache = {}
    model_templates = build_models()

    for feature_mode in FEATURE_MODES:
        print()
        print("=" * 72)
        print("FEATURE MODE:", feature_mode)
        print("=" * 72)

        X = np.vstack(
            [extract_features(recording, feature_mode) for recording in recordings]
        )
        feature_cache[feature_mode] = X
        print("Feature matrix:", X.shape)

        for model_name, model in model_templates.items():
            random_pred = np.asarray(
                cross_val_predict(model, X, y, cv=random_cv, n_jobs=-1),
                dtype=str,
            )
            session_pred = np.asarray(
                cross_val_predict(
                    model,
                    X,
                    y,
                    groups=session_groups,
                    cv=session_cv,
                    n_jobs=-1,
                ),
                dtype=str,
            )

            random_metrics = score(y, random_pred)
            session_metrics = score(y, session_pred)

            rows.append(
                {
                    "feature_mode": feature_mode,
                    "model": model_name,
                    "random_accuracy": random_metrics["accuracy"],
                    "random_balanced_accuracy": random_metrics[
                        "balanced_accuracy"
                    ],
                    "random_macro_f1": random_metrics["macro_f1"],
                    "session_holdout_accuracy": session_metrics["accuracy"],
                    "session_holdout_balanced_accuracy": session_metrics[
                        "balanced_accuracy"
                    ],
                    "session_holdout_macro_f1": session_metrics["macro_f1"],
                }
            )
            prediction_cache[(feature_mode, model_name)] = session_pred

            print(
                f"{model_name}: random={random_metrics['accuracy']:.4f}, "
                f"session_holdout={session_metrics['accuracy']:.4f}"
            )

    comparison = pd.DataFrame(rows).sort_values(
        [
            "session_holdout_balanced_accuracy",
            "session_holdout_macro_f1",
            "session_holdout_accuracy",
            "random_balanced_accuracy",
        ],
        ascending=False,
    ).reset_index(drop=True)

    selected_feature = str(comparison.iloc[0]["feature_mode"])
    selected_model_name = str(comparison.iloc[0]["model"])
    selected_predictions = prediction_cache[(selected_feature, selected_model_name)]
    selected_metrics = score(y, selected_predictions)

    print()
    print("=" * 72)
    print("FINAL COMPARISON")
    print("=" * 72)
    print(comparison.to_string(index=False))

    print()
    print("=" * 72)
    print("SELECTED VERTICAL A-Z MULTISESSION PIPELINE")
    print("=" * 72)
    print("Feature mode:", selected_feature)
    print("Model:", selected_model_name)
    print(f"Session-holdout accuracy: {selected_metrics['accuracy']:.4f}")
    print(
        "Session-holdout balanced accuracy:",
        f"{selected_metrics['balanced_accuracy']:.4f}",
    )
    print(f"Session-holdout macro F1: {selected_metrics['macro_f1']:.4f}")
    print()
    print(
        classification_report(
            y,
            selected_predictions,
            labels=LETTERS,
            digits=4,
            zero_division=0,
        )
    )

    direction_rows = []
    for held_out_session in sorted(np.unique(session_groups)):
        mask = session_groups == held_out_session
        direction_rows.append(
            {
                "held_out_session": held_out_session,
                "test_rows": int(mask.sum()),
                **score(y[mask], selected_predictions[mask]),
            }
        )
    directions = pd.DataFrame(direction_rows)
    print("SESSION DIRECTION RESULTS")
    print(directions.to_string(index=False))

    comparison.to_csv(COMPARISON_FILE, index=False)
    directions.to_csv(DIRECTIONS_FILE, index=False)

    predictions_df = pd.DataFrame(
        {
            "actual": y,
            "prediction": selected_predictions,
            "correct": y == selected_predictions,
            "session_id": session_groups,
        }
    )
    for column in [
        "participant_id",
        "trial_number",
        "dominant_hand",
        "source_file",
    ]:
        if column in df.columns:
            predictions_df[column] = df[column].to_numpy()
    predictions_df.to_csv(PREDICTIONS_FILE, index=False)

    pd.DataFrame(
        confusion_matrix(y, selected_predictions, labels=LETTERS),
        index=[f"actual_{letter}" for letter in LETTERS],
        columns=[f"pred_{letter}" for letter in LETTERS],
    ).to_csv(CONFUSION_FILE)

    selected_X = feature_cache[selected_feature]
    selected_model = build_models()[selected_model_name]
    selected_model.fit(selected_X, y)

    saved = {
        "model": selected_model,
        "model_name": selected_model_name,
        "feature_mode": selected_feature,
        "classes": LETTERS,
        "orientation_id": VERTICAL_POSE,
        "protocol_id": PROTOCOL_ID,
        "sample_interval_ms": SAMPLE_INTERVAL_MS,
        "sampling_rate_hz": 1000.0 / SAMPLE_INTERVAL_MS,
        "window_seconds": WINDOW_SECONDS,
        "num_samples": NUM_SAMPLES,
        "num_channels": NUM_CHANNELS,
        "num_segments": NUM_SEGMENTS,
        "training_rows": int(len(df)),
        "training_sessions": sorted(np.unique(session_groups).tolist()),
        "session_holdout_metrics": selected_metrics,
    }
    with open(MODEL_FILE, "wb") as handle:
        pickle.dump(saved, handle)

    summary_lines = [
        "40 MS VERTICAL A-Z MULTISESSION TRAINING SUMMARY\n",
        "=" * 70 + "\n",
        f"Rows: {len(df)}\n",
        f"Sessions: {len(np.unique(session_groups))}\n",
        f"Feature mode: {selected_feature}\n",
        f"Model: {selected_model_name}\n",
        f"Session-holdout accuracy: {selected_metrics['accuracy']:.4f}\n",
        f"Session-holdout balanced accuracy: "
        f"{selected_metrics['balanced_accuracy']:.4f}\n",
        f"Session-holdout macro F1: {selected_metrics['macro_f1']:.4f}\n\n",
        "FINAL COMPARISON\n",
        comparison.to_string(index=False),
        "\n\nSESSION DIRECTION RESULTS\n",
        directions.to_string(index=False),
        "\n\nSESSION-HELD-OUT CLASSIFICATION REPORT\n",
        classification_report(
            y,
            selected_predictions,
            labels=LETTERS,
            digits=4,
            zero_division=0,
        ),
    ]
    SUMMARY_FILE.write_text("".join(summary_lines))

    print()
    print("Saved model:", MODEL_FILE)
    print("Saved comparison:", COMPARISON_FILE)
    print("Saved predictions:", PREDICTIONS_FILE)
    print("Saved confusion matrix:", CONFUSION_FILE)
    print("Saved session directions:", DIRECTIONS_FILE)
    print("Saved summary:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
