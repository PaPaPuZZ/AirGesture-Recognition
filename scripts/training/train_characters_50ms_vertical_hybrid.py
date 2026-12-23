from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import pickle

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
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

OUT = BASE / "vertical_hybrid" / (
    "grouped_fusion_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

COLS = [
    f"value_{t}_{c}"
    for t in range(80)
    for c in range(6)
]

KEYS = ["session_id", "actual", "trial_number"]

PROBS = [f"prob_{c}" for c in CLASSES]

def require(condition, message):
    if not condition:
        raise ValueError(message)

def load(session_ids):
    frames = []

    for session in session_ids:
        files = list(DATA.glob(
            f"{PREFIX}_*_{session}_BOARD_FACE_VERTICAL.csv"
        ))

        require(len(files) == 1, str(files))

        df = pd.read_csv(
            files[0], dtype={"actual": str}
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
            "Invalid class counts"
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

        frames.append(df)

    return pd.concat(frames, ignore_index=True)

def recordings(df):
    X = df[COLS].to_numpy(dtype=np.float32)

    require(np.isfinite(X).all(), "Nonfinite readings")
    require(
        not pd.DataFrame(X).duplicated().any(),
        "Duplicate recordings"
    )

    X = X.reshape(-1, 80, 6)

    require(
        not np.any(np.all(X[:, :, :3] == 0, axis=2)),
        "Zero acceleration samples detected"
    )

    require(
        not np.any(
            np.all(np.ptp(X, axis=1) == 0, axis=1)
        ),
        "Frozen recordings detected"
    )

    return X

def features(X):
    rows = []

    for recording in X:
        values = []

        for segment in np.array_split(recording, 4):
            for channel in range(6):

                s = segment[:, channel].astype(float)
                d = np.diff(s)

                values.extend([
                    s.mean(),
                    s.std(),
                    s.min(),
                    s.max(),
                    np.ptp(s),
                    np.sqrt(np.mean(s**2)),
                    np.mean(np.abs(d)),
                    np.max(np.abs(d)),
                    np.sum(np.abs(d))
                ])

        rows.append(values)

    F = np.asarray(rows)
    require(F.shape[1] == 216, "Feature mismatch")
    return F

def load_cnn_predictions(df, path):

    saved = pd.read_csv(
        path, dtype={"actual": str, "prediction": str}
    )

    require(len(saved) == len(df), "CNN row mismatch")

    merged = df[KEYS].merge(
        saved[KEYS + ["prediction"] + PROBS],
        on=KEYS,
        validate="one_to_one",
        sort=False
    )

    require(
        len(merged) == len(df),
        "CNN prediction alignment failed"
    )

    require(
        merged[KEYS].reset_index(drop=True).equals(
            df[KEYS].reset_index(drop=True)
        ),
        "Row order mismatch"
    )

    p = merged[PROBS].to_numpy(dtype=float)

    require(
        np.isfinite(p).all()
        and (p >= 0).all()
        and np.allclose(p.sum(axis=1), 1, atol=1e-5),
        "Invalid CNN probabilities"
    )

    require(
        np.array_equal(
            CLASSES[p.argmax(axis=1)],
            merged["prediction"].to_numpy()
        ),
        "CNN prediction mismatch"
    )

    return p

def new_rf():
    return RandomForestClassifier(
        n_estimators=1600,
        random_state=42,
        n_jobs=-1
    )

def rf_probabilities(model, X):
    require(
        set(model.classes_) == set(CLASSES),
        "RF class mismatch"
    )

    order = [
        list(model.classes_).index(c)
        for c in CLASSES
    ]

    return model.predict_proba(X)[:, order]

def score(name, actual, p):
    pred = CLASSES[p.argmax(axis=1)]

    return {
        "model": name,
        "correct": int((actual == pred).sum()),
        "attempts": len(actual),
        "accuracy_pct": 100 * accuracy_score(actual, pred),
        "macro_f1": f1_score(
            actual, pred,
            labels=CLASSES,
            average="macro",
            zero_division=0
        )
    }

train_ids = [
    f"{SESSION}_{i:02d}" for i in range(1, 4)
]

test_ids = [
    f"{SESSION}_TEST_{i:02d}" for i in range(1, 3)
]

train = load(train_ids)

# Verify the training files have not changed
# since the original CNN experiment.
manifest = json.loads(
    (CNN / "manifest.json").read_text()
)

require(
    manifest["classes"] == CLASSES.tolist(),
    "CNN manifest class mismatch"
)

for name, expected in manifest["training_hashes"].items():
    actual_hash = hashlib.sha256(
        (ROOT / name).read_bytes()
    ).hexdigest()

    require(
        actual_hash == expected,
        f"Training file changed: {name}"
    )

X = recordings(train)
F = features(X)

y = train["actual"].to_numpy()
groups = train["session_id"].to_numpy()

cnn_oof = load_cnn_predictions(
    train,
    CNN / "session_holdout_predictions.csv"
)

rf_oof = np.zeros((len(y), N))

print("\nSESSION-HELD-OUT RANDOM FOREST")

for fold, (tr, te) in enumerate(
    LeaveOneGroupOut().split(F, y, groups), 1
):
    rf = new_rf()
    rf.fit(F[tr], y[tr])

    rf_oof[te] = rf_probabilities(rf, F[te])

    print(
        score(f"RF fold {fold}", y[te], rf_oof[te])
    )

print("\nGROUPED FUSION WEIGHT SELECTION")

rows = []

for w in np.linspace(0, 1, 11):

    p = w * rf_oof + (1 - w) * cnn_oof

    result = score("Hybrid", y, p)
    result["RF_weight"] = round(float(w), 2)
    result["CNN_weight"] = round(float(1 - w), 2)

    rows.append(result)

weights = pd.DataFrame(rows)

print(weights.round(4).to_string(index=False))

best = weights.sort_values(
    ["accuracy_pct", "macro_f1", "RF_weight"],
    ascending=False
).iloc[0]

w = float(best["RF_weight"])

print("\nSELECTED WEIGHTS")
print("Random Forest:", w)
print("CNN:", round(1 - w, 2))

# Freeze the weighting before evaluating certification.
rf = new_rf()
rf.fit(F, y)

test = load(test_ids)
test_X = recordings(test)

require(
    not pd.DataFrame(
        np.concatenate([
            X.reshape(-1, 480),
            test_X.reshape(-1, 480)
        ])
    ).duplicated().any(),
    "Duplicate training or certification data"
)

test_y = test["actual"].to_numpy()

p_rf = rf_probabilities(
    rf, features(test_X)
)

p_cnn = load_cnn_predictions(
    test,
    CNN / "certification/predictions.csv"
)

p_hybrid = w * p_rf + (1 - w) * p_cnn

models = {
    "Random Forest": p_rf,
    "CNN": p_cnn,
    "Hybrid": p_hybrid
}

results = []

print("\nCERTIFICATION COMPARISON")

for name, p in models.items():
    results.append(score(name, test_y, p))

summary = pd.DataFrame(results)
print(summary.round(4).to_string(index=False))

predictions = test[KEYS].copy()

for name, p in models.items():
    predictions[name] = CLASSES[p.argmax(axis=1)]

    predictions[name + "_correct"] = (
        predictions[name] == predictions["actual"]
    )

print("\nPER-CHARACTER RECOGNITION ACCURACY")

per_letter = predictions.groupby("actual")[
    [name + "_correct" for name in models]
].mean() * 100

print(per_letter.round(2).to_string())

print("\nCONFUSION PAIR ERRORS")

errors = predictions[
    ~predictions["Hybrid_correct"]
]

print(errors[
    ["actual", "Random Forest", "CNN", "Hybrid"]
].to_string(index=False))

OUT.mkdir(parents=True, exist_ok=False)

weights.to_csv(
    OUT / "grouped_weight_selection.csv", index=False
)

summary.to_csv(
    OUT / "certification_metrics.csv", index=False
)

predictions.to_csv(
    OUT / "certification_predictions.csv", index=False
)

per_letter.to_csv(
    OUT / "per_character_accuracy.csv"
)

pd.DataFrame(
    confusion_matrix(
        test_y,
        predictions["Hybrid"],
        labels=CLASSES
    ),
    index=CLASSES,
    columns=CLASSES
).to_csv(OUT / "hybrid_confusion.csv")

with open(OUT / "random_forest.pkl", "wb") as f:
    pickle.dump(rf, f)

(OUT / "fusion_config.json").write_text(
    json.dumps({
        "task": TASK,
        "classes": CLASSES.tolist(),
        "RF_weight": w,
        "CNN_weight": round(1-w, 2),
        "protocol": "MPU6050_80X6_50MS_4S",
        "features": 216,
        "cnn_model": str(
            (CNN / "vertical_cnn.keras").relative_to(ROOT)
        )
    }, indent=2)
)

print("\nHYBRID CLASSIFICATION REPORT")

print(classification_report(
    test_y,
    predictions["Hybrid"],
    labels=CLASSES,
    zero_division=0
))

print("\nSaved:", OUT)
print("Original models and datasets were NOT modified.")
print("50 MS HYBRID EXPERIMENT: COMPLETE")
