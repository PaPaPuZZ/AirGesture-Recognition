from pathlib import Path
from datetime import datetime
from time import perf_counter
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--task",
    choices=["letters", "numbers"],
    default="letters"
)

args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[2]
TASK = args.task

if TASK == "letters":
    CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    PREFIX = "letters_A_Z_50ms"
    SESSION = "AZ50_FACE_VERTICAL"
else:
    CLASSES = list("0123456789")
    PREFIX = "numbers_0_9_50ms"
    SESSION = "NUM50_FACE_VERTICAL"

CLASSES = np.array(CLASSES)
N = len(CLASSES)

DATA = ROOT / "data" / TASK / "board_pose_study_50ms_4s"
BASE = ROOT / "results" / TASK / "board_pose_study_50ms_4s"

CNN = BASE / "vertical_cnn/epochs_60_seed_42"

HYBRID_RUNS = {
    "letters": "grouped_fusion_20261216_011932",
    "numbers": "grouped_fusion_20261216_012006"
}

HYBRID = (
    BASE / "vertical_hybrid" / HYBRID_RUNS[TASK]
)

OUT = BASE / "vertical_dtw" / (
    "experiment_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

COLS = [
    f"value_{t}_{c}"
    for t in range(80)
    for c in range(6)
]

KEYS = ["session_id", "actual", "trial_number"]

WINDOWS = [5, 10, 15]
NEIGHBORS = [1, 3, 5]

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
            set(df["protocol_id"]) ==
            {"MPU6050_80X6_50MS_4S"},
            "Protocol mismatch"
        )

        require(
            set(df["orientation_id"]) ==
            {"BOARD_FACE_VERTICAL"},
            "Orientation mismatch"
        )

        require(
            (df["sample_interval_ms"] == 50).all()
            and (df["window_seconds"] == 4).all(),
            "Sampling mismatch"
        )

        require(
            len(df) == N * 5
            and set(df["actual"]) == set(CLASSES)
            and (df["actual"].value_counts() == 5).all(),
            "Incorrect class counts"
        )

        require(
            not df.duplicated(KEYS).any(),
            "Duplicate trial identifiers"
        )

        require(
            set(c for c in df if c.startswith("value_"))
            == set(COLS),
            "Incorrect sensor columns"
        )

        hashes[str(path.relative_to(ROOT))] = (
            hashlib.sha256(path.read_bytes()).hexdigest()
        )

        frames.append(df)

        print(session, ": PASS")

    df = pd.concat(frames, ignore_index=True)

    values = df[COLS].to_numpy(dtype=np.float64)

    require(
        np.isfinite(values).all(),
        "Invalid sensor values"
    )

    require(
        not pd.DataFrame(values).duplicated().any(),
        "Duplicate recordings"
    )

    X = values.reshape(-1, 80, 6)

    require(
        not np.any(
            np.all(X[:, :, :3] == 0, axis=2)
        ),
        "Zero acceleration samples detected"
    )

    require(
        not np.any(
            np.all(np.ptp(X, axis=1) == 0, axis=1)
        ),
        "Frozen recordings detected"
    )

    y = df["actual"].to_numpy()

    return df, X, y, hashes


def normalize_fit(X):

    mean = X.mean(axis=(0, 1))
    std = X.std(axis=(0, 1))

    std = np.maximum(std, 1e-8)

    return mean, std


def dtw_distances(query, templates, window):

    # Dependent multivariate DTW:
    # one shared alignment across all six channels.

    count, steps, channels = templates.shape

    require(
        query.shape == (steps, channels),
        "DTW shape mismatch"
    )

    prev = np.full(
        (count, steps + 1),
        np.inf
    )

    prev[:, 0] = 0.0

    for i in range(1, steps + 1):

        curr = np.full_like(prev, np.inf)

        low = max(1, i - window)
        high = min(steps, i + window)

        local = np.sum(
            (
                templates[:, low-1:high, :]
                - query[i-1][None, None, :]
            ) ** 2,
            axis=2
        )

        for j in range(low, high + 1):

            curr[:, j] = local[:, j-low] + np.minimum(
                np.minimum(prev[:, j], curr[:, j-1]),
                prev[:, j-1]
            )

        prev = curr

    return np.sqrt(
        prev[:, steps] / steps
    )


def distance_matrix(X_query, X_train, window):

    matrix = np.empty(
        (len(X_query), len(X_train)),
        dtype=float
    )

    for i, query in enumerate(X_query):

        matrix[i] = dtw_distances(
            query,
            X_train,
            window
        )

    require(
        np.isfinite(matrix).all(),
        "Invalid DTW distances"
    )

    return matrix


def knn_scores(distances, labels, k):

    order = np.argsort(
        distances,
        axis=1,
        kind="stable"
    )[:, :k]

    nearest = labels[order]

    d = np.take_along_axis(
        distances, order, axis=1
    )

    weights = 1.0 / np.maximum(d, 1e-8)

    scores = np.zeros(
        (len(distances), N)
    )

    for j, character in enumerate(CLASSES):

        scores[:, j] = np.sum(
            weights * (nearest == character),
            axis=1
        )

    return scores / scores.sum(
        axis=1, keepdims=True
    )


def metrics(name, y, p):

    pred = CLASSES[p.argmax(axis=1)]

    return {
        "evaluation": name,
        "correct": int((pred == y).sum()),
        "attempts": len(y),
        "accuracy_pct": 100 * accuracy_score(y, pred),
        "macro_f1": f1_score(
            y, pred,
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

print("\nDTW TRAINING DATA VALIDATION")

train, X, y, hashes = load_sessions(train_ids)

manifest = json.loads(
    (CNN / "manifest.json").read_text()
)

require(
    manifest["training_hashes"] == hashes,
    "Training data differs from CNN experiment"
)

groups = train["session_id"].to_numpy()

print("Training shape:", X.shape)

oof = {
    (window, k): np.zeros((len(y), N))
    for window in WINDOWS
    for k in NEIGHBORS
}

print("\nSESSION-HELD-OUT DTW EVALUATION")
print("=" * 65)

start = perf_counter()

for fold, (tr, te) in enumerate(
    LeaveOneGroupOut().split(X, y, groups),
    1
):

    mean, std = normalize_fit(X[tr])

    X_train = (X[tr] - mean) / std
    X_test = (X[te] - mean) / std

    print(
        "\nFold", fold,
        "| Held out:", groups[te[0]],
        flush=True
    )

    for window in WINDOWS:

        D = distance_matrix(
            X_test, X_train, window
        )

        for k in NEIGHBORS:

            p = knn_scores(
                D, y[tr], k
            )

            oof[(window, k)][te] = p

            result = metrics(
                "fold", y[te], p
            )

            print(
                f"Window={window:2d} | K={k} | "
                f"{result['correct']}/{len(te)} | "
                f"{result['accuracy_pct']:.2f}%",
                flush=True
            )

rows = []

for (window, k), p in oof.items():

    result = metrics(
        "session_holdout", y, p
    )

    result["window"] = window
    result["k"] = k

    rows.append(result)

comparison = pd.DataFrame(rows)

comparison = comparison.sort_values(
    ["accuracy_pct", "macro_f1", "window", "k"],
    ascending=[False, False, True, True]
)

print("\nDTW CONFIGURATION COMPARISON")
print("=" * 65)

print(comparison.round(4).to_string(index=False))

best = comparison.iloc[0]

window = int(best["window"])
k = int(best["k"])

print("\nSELECTED DTW CONFIGURATION")
print("Window:", window)
print("Neighbors:", k)
print("Session holdout:", best["accuracy_pct"])
print("Macro F1:", best["macro_f1"])

training_seconds = perf_counter() - start

# Configuration frozen before loading certification.

mean, std = normalize_fit(X)
templates = (X - mean) / std

test, X_test, y_test, test_hashes = (
    load_sessions(test_ids)
)

combined = np.concatenate([
    X.reshape(-1, 480),
    X_test.reshape(-1, 480)
])

require(
    not pd.DataFrame(combined).duplicated().any(),
    "Training/test duplicate recordings"
)

X_test = (X_test - mean) / std

print("\nCERTIFICATION EVALUATION", flush=True)

start = perf_counter()

D = distance_matrix(
    X_test,
    templates,
    window
)

p_test = knn_scores(D, y, k)

inference_seconds = (
    perf_counter() - start
)

pred = CLASSES[p_test.argmax(axis=1)]

summary = []

for session in test_ids:

    mask = (
        test["session_id"].to_numpy()
        == session
    )

    summary.append(
        metrics(
            session,
            y_test[mask],
            p_test[mask]
        )
    )

summary.append(
    metrics(
        "certification_combined",
        y_test,
        p_test
    )
)

summary = pd.DataFrame(summary)

print("\nDTW CERTIFICATION RESULTS")
print("=" * 65)

print(summary.round(4).to_string(index=False))

report = classification_report(
    y_test,
    pred,
    labels=CLASSES,
    zero_division=0
)

print("\nDTW CLASSIFICATION REPORT")
print(report)

paired = test[KEYS].copy()

paired["DTW"] = pred
paired["DTW_correct"] = pred == y_test

for i, character in enumerate(CLASSES):

    paired[f"prob_{character}"] = p_test[:, i]

# Compare against existing 50 ms hybrid results.

baseline = pd.read_csv(
    HYBRID / "certification_predictions.csv",
    dtype={
        "actual": str,
        "Random Forest": str,
        "CNN": str,
        "Hybrid": str
    }
)

require(
    len(baseline) == len(test),
    "Baseline row count mismatch"
)

paired = paired.merge(
    baseline[
        KEYS + ["Random Forest", "CNN", "Hybrid"]
    ],
    on=KEYS,
    validate="one_to_one"
)

require(
    len(paired) == len(test),
    "Baseline alignment failed"
)

for name in ["Random Forest", "CNN", "Hybrid"]:

    paired[name + "_correct"] = (
        paired[name] == paired["actual"]
    )

print("\nFINAL FOUR-MODEL COMPARISON")
print("=" * 65)

for name in ["Random Forest", "CNN", "Hybrid", "DTW"]:

    correct = (
        paired[name] == paired["actual"]
    )

    print(
        f"{name:16s}: "
        f"{correct.sum()}/{len(paired)} "
        f"({100*correct.mean():.2f}%)"
    )

print("\nPER-CHARACTER RECOGNITION ACCURACY")

per_character = paired.groupby("actual")[
    [
        "Random Forest_correct",
        "CNN_correct",
        "Hybrid_correct",
        "DTW_correct"
    ]
].mean() * 100

print(per_character.round(2).to_string())

recovered = paired[
    paired["DTW_correct"]
    & ~paired["Hybrid_correct"]
]

lost = paired[
    ~paired["DTW_correct"]
    & paired["Hybrid_correct"]
]

print("\nHYBRID ERRORS CORRECTED BY DTW:", len(recovered))
print("HYBRID CORRECT LOST BY DTW:", len(lost))

print("\nRECOVERED GESTURES")

print(recovered[
    KEYS + ["Hybrid", "DTW"]
].to_string(index=False))

OUT.mkdir(parents=True, exist_ok=False)

comparison.to_csv(
    OUT / "configuration_comparison.csv",
    index=False
)

summary.to_csv(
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
    confusion_matrix(y_test, pred, labels=CLASSES),
    index=CLASSES,
    columns=CLASSES
).to_csv(OUT / "confusion_matrix.csv")

selected_oof = train[KEYS].copy()

for i, character in enumerate(CLASSES):

    selected_oof[f"prob_{character}"] = (
        oof[(window, k)][:, i]
    )

selected_oof["prediction"] = CLASSES[
    oof[(window, k)].argmax(axis=1)
]

selected_oof.to_csv(
    OUT / "session_holdout_predictions.csv",
    index=False
)

np.savez_compressed(
    OUT / "dtw_model.npz",
    templates=templates,
    labels=y.astype(str),
    mean=mean,
    std=std,
    classes=CLASSES,
    window=window,
    k=k
)

(OUT / "classification_report.txt").write_text(report)

(OUT / "manifest.json").write_text(
    json.dumps({
        "task": TASK,
        "classes": CLASSES.tolist(),
        "window": window,
        "k": k,
        "training_hashes": hashes,
        "test_hashes": test_hashes,
        "training_evaluation_seconds": training_seconds,
        "test_seconds": inference_seconds
    }, indent=2)
)

print("\nCOMPUTATIONAL PERFORMANCE")

print(
    "Validation runtime:",
    round(training_seconds, 2),
    "seconds"
)

print(
    "Average DTW computation:",
    round(inference_seconds / len(test) * 1000, 2),
    "ms per gesture"
)

print(
    "Compressed model file:",
    (OUT / "dtw_model.npz").stat().st_size,
    "bytes"
)

print("\nSaved:", OUT)
print("Original models and datasets were NOT modified.")
print("DTW EXPERIMENT: COMPLETE")
