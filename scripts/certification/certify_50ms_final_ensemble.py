from pathlib import Path
from datetime import datetime
from time import perf_counter
import argparse
import json
import sys

import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0, str(ROOT / "scripts/inference")
)

from ensemble_50ms import (
    GestureEnsemble,
    SENSOR_COLS,
    validate_recording,
    sha256
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--task",
    choices=["letters", "numbers"],
    required=True
)

parser.add_argument(
    "--mode",
    choices=["freeze", "certify"],
    required=True
)

args = parser.parse_args()

TASK = args.task

BASE = (
    ROOT / "results" / TASK
    / "board_pose_study_50ms_4s"
)

DATA = (
    ROOT / "data" / TASK
    / "board_pose_study_50ms_4s"
)

FREEZE = BASE / "frozen_ensemble_v1"

if TASK == "letters":
    PREFIX = "letters_A_Z_50ms"
    SESSION = "AZ50_FACE_VERTICAL"
    CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    EXPECTED_WEIGHTS = [0.675, 0.075, 0.25]
    EXPECTED_CORRECT = 249
else:
    PREFIX = "numbers_0_9_50ms"
    SESSION = "NUM50_FACE_VERTICAL"
    CLASSES = list("0123456789")
    EXPECTED_WEIGHTS = [0.81, 0.09, 0.10]
    EXPECTED_CORRECT = 100

KEYS = [
    "session_id",
    "actual",
    "trial_number"
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_sessions(session_ids):

    frames = []
    hashes = {}

    for session in session_ids:

        files = list(DATA.glob(
            f"{PREFIX}_*_{session}"
            "_BOARD_FACE_VERTICAL.csv"
        ))

        require(
            len(files) == 1,
            f"Expected one dataset for {session}: {files}"
        )

        path = files[0]

        df = pd.read_csv(
            path, dtype={"actual": str}
        )

        require(
            set(df["session_id"]) == {session},
            "Session mismatch"
        )

        require(
            set(df["orientation_id"]) ==
            {"BOARD_FACE_VERTICAL"},
            "Orientation mismatch"
        )

        require(
            set(df["protocol_id"]) ==
            {"MPU6050_80X6_50MS_4S"}
            and (df["sample_interval_ms"] == 50).all()
            and (df["window_seconds"] == 4).all(),
            "Sampling protocol mismatch"
        )

        require(
            len(df) == len(CLASSES) * 5
            and set(df["actual"]) == set(CLASSES)
            and (df["actual"].value_counts() == 5).all(),
            "Invalid class counts"
        )

        require(
            not df.duplicated(KEYS).any(),
            "Duplicate trial identifiers"
        )

        for recording in df[SENSOR_COLS].to_numpy():
            validate_recording(
                recording.reshape(80, 6)
            )

        hashes[str(path.relative_to(ROOT))] = sha256(path)

        frames.append(df)

        print(session, ": PASS")

    df = pd.concat(frames, ignore_index=True)

    require(
        not df.duplicated(SENSOR_COLS).any(),
        "Duplicate sensor recordings"
    )

    return df, hashes


def predict_all(engine, df):

    rows = []

    for recording in df[SENSOR_COLS].to_numpy():

        start = perf_counter()

        result = engine.predict(
            recording.reshape(80, 6)
        )

        result["inference_ms"] = (
            perf_counter() - start
        ) * 1000

        rows.append(result)

    predictions = pd.concat([
        df[KEYS].reset_index(drop=True),
        pd.DataFrame(rows)
    ], axis=1)

    predictions["correct"] = (
        predictions["actual"] ==
        predictions["prediction"]
    )

    return predictions


def find_ensemble():

    candidates = sorted(
        (BASE / "vertical_ensemble")
        .glob("experiment_*"),
        reverse=True
    )

    for folder in candidates:

        config_path = folder / "ensemble_config.json"
        paired_path = folder / "paired_predictions.csv"

        if not (
            config_path.exists()
            and paired_path.exists()
        ):
            continue

        config = json.loads(
            config_path.read_text()
        )

        weights = [
            config["RF_weight"],
            config["CNN_weight"],
            config["DTW_weight"]
        ]

        if (
            config["classes"] == CLASSES
            and np.allclose(weights, EXPECTED_WEIGHTS)
        ):
            return folder

    raise FileNotFoundError(
        "No matching ensemble configuration"
    )


if args.mode == "freeze":

    require(
        not FREEZE.exists(),
        "Frozen configuration already exists"
    )

    folder = find_ensemble()

    config_path = folder / "ensemble_config.json"

    engine = GestureEnsemble(config_path)

    for category in [
        "training_hashes", "test_hashes"
    ]:
        for name, expected in engine.config[category].items():

            require(
                sha256(ROOT / name) == expected,
                f"Original dataset changed: {name}"
            )

    old_ids = [
        f"{SESSION}_TEST_{i:02d}"
        for i in range(1, 3)
    ]

    df, hashes = load_sessions(old_ids)

    require(
        hashes == engine.config["test_hashes"],
        "Development test hash mismatch"
    )

    replay = predict_all(engine, df)

    baseline = pd.read_csv(
        folder / "paired_predictions.csv",
        dtype={
            "actual": str,
            "Ensemble": str,
            "Random Forest": str,
            "CNN": str,
            "DTW": str
        }
    )

    comparison = replay.merge(
        baseline[
            KEYS + [
                "Ensemble",
                "Random Forest",
                "CNN",
                "DTW"
            ]
        ],
        on=KEYS,
        validate="one_to_one"
    )

    require(
        len(comparison) == len(df),
        "Replay alignment failure"
    )

    checks = [
        ("prediction", "Ensemble"),
        ("rf_prediction", "Random Forest"),
        ("cnn_prediction", "CNN"),
        ("dtw_prediction", "DTW")
    ]

    passed = True

    print("\nRAW SENSOR REPLAY VALIDATION")

    for new, old in checks:

        matches = comparison[new] == comparison[old]

        print(
            old,
            f": {matches.sum()}/{len(matches)} match"
        )

        if not matches.all():
            passed = False

            print(comparison.loc[
                ~matches,
                KEYS + [new, old]
            ].to_string(index=False))

    require(
        passed,
        "Replay mismatch: do not freeze yet"
    )

    require(
        replay["correct"].sum() == EXPECTED_CORRECT,
        "Original accuracy not reproduced"
    )

    manifest = {
        "task": TASK,
        "classes": CLASSES,
        "source_config": str(
            config_path.relative_to(ROOT)
        ),
        "source_config_hash": sha256(config_path),
        "weights": EXPECTED_WEIGHTS,
        "model_hashes": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in engine.model_paths.values()
        },
        "inference_code_hash": sha256(
            ROOT / "scripts/inference/ensemble_50ms.py"
        ),
        "training_hashes":
            engine.config["training_hashes"],
        "development_test_hashes":
            engine.config["test_hashes"],
        "specialist_enabled": False
    }

    FREEZE.mkdir(parents=True, exist_ok=False)

    (FREEZE / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    replay.to_csv(
        FREEZE / "development_replay.csv",
        index=False
    )

    print(
        "Correct:",
        int(replay["correct"].sum()),
        "/", len(replay)
    )

    print(
        "Accuracy:",
        round(100 * replay["correct"].mean(), 4)
    )

    print("\nMODEL FREEZE: PASS")
    print("Saved:", FREEZE)


else:

    manifest = json.loads(
        (FREEZE / "manifest.json").read_text()
    )

    config_path = ROOT / manifest["source_config"]

    require(
        manifest["task"] == TASK
        and manifest["classes"] == CLASSES
        and np.allclose(
            manifest["weights"], EXPECTED_WEIGHTS
        ),
        "Frozen configuration mismatch"
    )

    require(
        sha256(config_path) ==
        manifest["source_config_hash"],
        "Ensemble configuration modified"
    )

    require(
        sha256(
            ROOT / "scripts/inference/ensemble_50ms.py"
        ) == manifest["inference_code_hash"],
        "Inference code modified"
    )

    for name, expected in manifest["model_hashes"].items():

        require(
            sha256(ROOT / name) == expected,
            f"Model modified: {name}"
        )

    previous = []

    for category in [
        "training_hashes",
        "development_test_hashes"
    ]:

        for name, expected in manifest[category].items():

            path = ROOT / name

            require(
                sha256(path) == expected,
                f"Original dataset modified: {name}"
            )

            previous.append(
                pd.read_csv(path)[SENSOR_COLS]
            )

    print("FROZEN MODEL VALIDATION: PASS")

    final_ids = [
        f"{SESSION}_FINAL_{i:02d}"
        for i in range(1, 3)
    ]

    df, hashes = load_sessions(final_ids)

    all_previous = pd.concat(
        previous, ignore_index=True
    )

    previous_and_new = pd.concat([
        all_previous,
        df[SENSOR_COLS]
    ], ignore_index=True)

    require(
        not previous_and_new.duplicated().any(),
        "Duplicate training/development/final recordings"
    )

    engine = GestureEnsemble(config_path)

    predictions = predict_all(engine, df)

    print("\nINDEPENDENT FINAL CERTIFICATION")

    for session, part in predictions.groupby("session_id"):

        print(
            session,
            f": {part['correct'].sum()}/{len(part)}",
            f"({100*part['correct'].mean():.2f}%)"
        )

    print("\nCOMBINED FINAL RESULTS")

    print(
        "Correct:",
        int(predictions["correct"].sum()),
        "/", len(predictions)
    )

    print(
        "Accuracy:",
        round(100 * predictions["correct"].mean(), 4)
    )

    print(
        "Macro F1:",
        f1_score(
            predictions["actual"],
            predictions["prediction"],
            labels=CLASSES,
            average="macro",
            zero_division=0
        )
    )

    print("\nPER-CHARACTER CLASSIFICATION REPORT")

    report = classification_report(
        predictions["actual"],
        predictions["prediction"],
        labels=CLASSES,
        zero_division=0
    )

    print(report)

    print("\nINCORRECT PREDICTIONS")

    print(predictions.loc[
        ~predictions["correct"],
        KEYS + [
            "prediction", "score", "margin"
        ]
    ].to_string(index=False))

    print("\nCOMPUTATIONAL PERFORMANCE")

    print(
        "Median inference ms:",
        predictions["inference_ms"].median()
    )

    print(
        "95th percentile inference ms:",
        predictions["inference_ms"].quantile(0.95)
    )

    OUT = FREEZE / (
        "certification_" +
        datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    OUT.mkdir(parents=True, exist_ok=False)

    predictions.to_csv(
        OUT / "predictions.csv",
        index=False
    )

    pd.DataFrame(
        confusion_matrix(
            predictions["actual"],
            predictions["prediction"],
            labels=CLASSES
        ),
        index=CLASSES,
        columns=CLASSES
    ).to_csv(OUT / "confusion_matrix.csv")

    (OUT / "classification_report.txt").write_text(
        report
    )

    (OUT / "test_hashes.json").write_text(
        json.dumps(hashes, indent=2)
    )

    print("\nFINAL CERTIFICATION: COMPLETE")
    print("Saved:", OUT)

print("Original models and datasets were NOT modified.")
