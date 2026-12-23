from pathlib import Path
from datetime import datetime
from time import perf_counter
import argparse
import hashlib
import json
import joblib

import aeon
import numpy as np
import pandas as pd

from aeon.classification.convolution_based import (
    MiniRocketClassifier
)

from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--task",
    choices=["letters", "numbers"],
    required=True
)

args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[2]
TASK = args.task

if TASK == "letters":
    CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    PREFIX = "letters_A_Z_50ms"
    SESSION = "AZ50_FACE_VERTICAL"
    DTW_RUN = "experiment_20261216_142454"
else:
    CLASSES = list("0123456789")
    PREFIX = "numbers_0_9_50ms"
    SESSION = "NUM50_FACE_VERTICAL"
    DTW_RUN = "experiment_20261216_133331"

DATA = (
    ROOT / "data" / TASK
    / "board_pose_study_50ms_4s"
)

BASE = (
    ROOT / "results" / TASK
    / "board_pose_study_50ms_4s"
)

CNN = BASE / "vertical_cnn/epochs_60_seed_42"

DTW = BASE / "vertical_dtw" / DTW_RUN

OUT = BASE / "vertical_minirocket" / (
    "experiment_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

COLS = [
    f"value_{t}_{c}"
    for t in range(80)
    for c in range(6)
]

KEYS = [
    "session_id",
    "actual",
    "trial_number"
]

KERNELS = 10000
SEED = 42

def require(condition, message):

    if not condition:
        raise ValueError(message)


def load_sessions(ids):

    frames = []
    hashes = {}

    for session in ids:

        files = list(DATA.glob(
            f"{PREFIX}_*_{session}_BOARD_FACE_VERTICAL.csv"
        ))

        require(
            len(files) == 1,
            f"Invalid files for {session}: {files}"
        )

        path = files[0]

        df = pd.read_csv(
            path,
            dtype={"actual": str}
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
            {"MPU6050_80X6_50MS_4S"},
            "Protocol mismatch"
        )

        require(
            (df["sample_interval_ms"] == 50).all()
            and (df["window_seconds"] == 4).all(),
            "Sampling mismatch"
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

        require(
            set(c for c in df if c.startswith("value_"))
            == set(COLS),
            "Invalid sensor columns"
        )

        hashes[str(path.relative_to(ROOT))] = (
            hashlib.sha256(path.read_bytes()).hexdigest()
        )

        frames.append(df)

        print(session, ": PASS")

    df = pd.concat(frames, ignore_index=True)

    flat = df[COLS].to_numpy(dtype=np.float32)

    require(
        np.isfinite(flat).all(),
        "Invalid sensor readings"
    )

    require(
        not pd.DataFrame(flat).duplicated().any(),
        "Duplicate recordings"
    )

    X = flat.reshape(-1, 80, 6)

    require(
        not np.any(
            np.all(X[:, :, :3] == 0, axis=2)
        ),
        "Zero acceleration samples"
    )

    require(
        not np.any(
            np.all(np.ptp(X, axis=1) == 0, axis=1)
        ),
        "Frozen recordings"
    )

    # MiniRocket requires channels before time steps.

    X = X.transpose(0, 2, 1).copy()

    y = df["actual"].to_numpy()

    return df, X, y, hashes


def new_model():

    # Fixed regularization for a controlled baseline.

    return MiniRocketClassifier(
        n_kernels=KERNELS,
        estimator=RidgeClassifier(alpha=1.0),
        random_state=SEED,
        n_jobs=1
    )


def score(name, actual, pred):

    return {
        "evaluation": name,
        "correct": int((actual == pred).sum()),
        "attempts": len(actual),
        "accuracy_pct": 100 * (actual == pred).mean(),
        "macro_f1": f1_score(
            actual,
            pred,
            labels=CLASSES,
            average="macro",
            zero_division=0
        )
    }


train_ids = [
    f"{SESSION}_{i:02d}"
    for i in range(1, 4)
]

test_ids = [
    f"{SESSION}_TEST_{i:02d}"
    for i in range(1, 3)
]

train, X, y, hashes = load_sessions(train_ids)

manifest = json.loads(
    (CNN / "manifest.json").read_text()
)

require(
    manifest["training_hashes"] == hashes,
    "Training data differs from CNN experiment"
)

groups = train["session_id"].to_numpy()

print("\nDATASET VALIDATION: PASS")
print("Training shape:", X.shape)

oof = np.empty(len(y), dtype="<U1")

metrics = []

print("\nSESSION-HELD-OUT MINIROCKET")

start = perf_counter()

for fold, (tr, te) in enumerate(
    LeaveOneGroupOut().split(X, y, groups),
    1
):

    model = new_model()

    model.fit(X[tr], y[tr])

    pred = model.predict(X[te])

    oof[te] = pred

    row = score(f"fold_{fold}", y[te], pred)

    metrics.append(row)

    print(
        "Held out:", groups[te[0]],
        "|", row,
        flush=True
    )

metrics.append(
    score("session_holdout", y, oof)
)

print("\nGROUPED RESULTS")

print(
    pd.DataFrame(metrics)
    .round(4)
    .to_string(index=False)
)

validation_seconds = perf_counter() - start

print("\nFINAL MODEL TRAINING")

model = new_model()
model.fit(X, y)

# Load test recordings only after final training.

test, X_test, Y, test_hashes = (
    load_sessions(test_ids)
)

dtw_manifest = json.loads(
    (DTW / "manifest.json").read_text()
)

require(
    dtw_manifest["test_hashes"] == test_hashes,
    "Test data differs from DTW experiment"
)

require(
    not pd.DataFrame(
        np.concatenate([
            X.reshape(-1, 480),
            X_test.reshape(-1, 480)
        ])
    ).duplicated().any(),
    "Duplicate training or testing data"
)

start = perf_counter()

pred = model.predict(X_test)

batch_seconds = perf_counter() - start

# Measure warmed-up, individual gesture predictions.

model.predict(X_test[:1])

start = perf_counter()

single_predictions = np.array([
    model.predict(X_test[i:i+1])[0]
    for i in range(len(X_test))
])

single_seconds = perf_counter() - start

require(
    np.array_equal(pred, single_predictions),
    "Batch/single prediction mismatch"
)

test_metrics = []

for session in test_ids:

    mask = (
        test["session_id"].to_numpy()
        == session
    )

    test_metrics.append(
        score(session, Y[mask], pred[mask])
    )

test_metrics.append(
    score("certification_combined", Y, pred)
)

print("\nMINIROCKET CERTIFICATION RESULTS")

print(
    pd.DataFrame(test_metrics)
    .round(4)
    .to_string(index=False)
)

report = classification_report(
    Y,
    pred,
    labels=CLASSES,
    zero_division=0
)

print("\nMINIROCKET CLASSIFICATION REPORT")
print(report)

paired = test[KEYS].copy()

paired["MiniRocket"] = pred

paired["MiniRocket_correct"] = (
    paired["MiniRocket"] == paired["actual"]
)

# Locate an existing complete three-model experiment.

ensemble_root = BASE / "vertical_ensemble"

candidates = sorted(
    ensemble_root.glob("experiment_*"),
    reverse=True
)

selected = None

for folder in candidates:

    config_path = folder / "ensemble_config.json"
    prediction_path = folder / "paired_predictions.csv"

    if not (
        config_path.exists()
        and prediction_path.exists()
    ):
        continue

    config = json.loads(config_path.read_text())

    if (
        config.get("training_hashes") == hashes
        and config.get("test_hashes") == test_hashes
    ):
        selected = folder
        break

require(
    selected is not None,
    "No matching complete ensemble experiment"
)

baseline = pd.read_csv(
    selected / "paired_predictions.csv",
    dtype={
        "actual": str,
        "Random Forest": str,
        "CNN": str,
        "DTW": str,
        "Hybrid": str,
        "Ensemble": str
    }
)

MODELS = [
    "Random Forest",
    "CNN",
    "DTW",
    "Hybrid",
    "Ensemble"
]

require(
    len(baseline) == len(test),
    "Ensemble row count mismatch"
)

paired = paired.merge(
    baseline[KEYS + MODELS],
    on=KEYS,
    validate="one_to_one"
)

require(
    len(paired) == len(test),
    "Prediction alignment failure"
)

for name in MODELS:

    paired[name + "_correct"] = (
        paired[name] == paired["actual"]
    )

print("\nFINAL MODEL COMPARISON")

for name in MODELS + ["MiniRocket"]:

    correct = paired[name + "_correct"]

    print(
        f"{name:16s}: "
        f"{correct.sum()}/{len(correct)} "
        f"({100*correct.mean():.2f}%)"
    )

recovered = paired[
    paired["MiniRocket_correct"]
    & ~paired["Ensemble_correct"]
]

lost = paired[
    ~paired["MiniRocket_correct"]
    & paired["Ensemble_correct"]
]

print("\nENSEMBLE ERRORS RECOVERED:", len(recovered))
print("ENSEMBLE CORRECT LOST:", len(lost))

print("\nRECOVERED GESTURES")

print(recovered[
    KEYS + ["Ensemble", "MiniRocket"]
].to_string(index=False))

per_character = paired.groupby("actual")[
    [
        name + "_correct"
        for name in MODELS + ["MiniRocket"]
    ]
].mean() * 100

print("\nPER-CHARACTER COMPARISON")
print(per_character.round(2).to_string())

OUT.mkdir(parents=True, exist_ok=False)

pd.DataFrame(metrics).to_csv(
    OUT / "training_metrics.csv",
    index=False
)

pd.DataFrame(test_metrics).to_csv(
    OUT / "certification_metrics.csv",
    index=False
)

paired.to_csv(
    OUT / "paired_predictions.csv",
    index=False
)

per_character.to_csv(
    OUT / "per_character_accuracy.csv"
)

pd.DataFrame(
    confusion_matrix(Y, pred, labels=CLASSES),
    index=CLASSES,
    columns=CLASSES
).to_csv(OUT / "confusion_matrix.csv")

train_predictions = train[KEYS].copy()
train_predictions["prediction"] = oof

train_predictions.to_csv(
    OUT / "session_holdout_predictions.csv",
    index=False
)

model_path = OUT / "minirocket_model.joblib"

joblib.dump(model, model_path, compress=3)

restored = joblib.load(model_path)

require(
    np.array_equal(
        pred,
        restored.predict(X_test)
    ),
    "Reloaded predictions differ"
)

(OUT / "classification_report.txt").write_text(report)

(OUT / "manifest.json").write_text(
    json.dumps({
        "task": TASK,
        "classes": CLASSES,
        "aeon_version": aeon.__version__,
        "n_kernels": KERNELS,
        "ridge_alpha": 1.0,
        "seed": SEED,
        "input_shape": [6, 80],
        "training_hashes": hashes,
        "test_hashes": test_hashes,
        "ensemble_reference": str(
            selected.relative_to(ROOT)
        )
    }, indent=2)
)

print("\nCOMPUTATIONAL PERFORMANCE")

print(
    "Grouped validation seconds:",
    round(validation_seconds, 2)
)

print(
    "Batch average milliseconds:",
    round(batch_seconds / len(X_test) * 1000, 3)
)

print(
    "Single gesture milliseconds:",
    round(single_seconds / len(X_test) * 1000, 3)
)

print(
    "Compressed model bytes:",
    model_path.stat().st_size
)

print("\nMODEL SAVING AND RELOADING: PASS")
print("Saved:", OUT)
print("Original models and data were NOT modified.")
print("MINIROCKET EXPERIMENT: COMPLETE")
