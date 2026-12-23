from pathlib import Path
from datetime import datetime
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--sessions",
    nargs="+",
    required=True
)

args = parser.parse_args()

assert len(set(args.sessions)) == len(args.sessions)

ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "results/letters/board_pose_study_40ms"

CERT = BASE / "vertical_multisession/certification"

CNN = (
    BASE / "vertical_cnn/epochs_60_seed_42"
    / "letters_vertical_cnn.keras"
)

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CLASSES = np.array(LETTERS)

RF_WEIGHT = 0.90
CNN_WEIGHT = 0.10

SENSOR_COLS = [
    f"value_{t}_{c}"
    for t in range(100)
    for c in range(6)
]

PROB_COLS = [
    f"prob_{c}" for c in LETTERS
]

model = tf.keras.models.load_model(
    CNN, compile=False
)

frames = []

print("\nFIXED 90/10 HYBRID CERTIFICATION")
print("=" * 65)

for stamp in args.sessions:

    prefix = f"letters_A_Z_40ms_vertical_{stamp}"

    raw = pd.read_csv(
        CERT / f"{prefix}_raw.csv"
    )

    rf = pd.read_csv(
        CERT / f"{prefix}_results.csv"
    ).rename(columns={
        "prediction": "rf_prediction"
    })

    assert len(raw) == len(rf) == 130

    df = raw.merge(
        rf[
            ["actual", "trial_number",
             "rf_prediction"] + PROB_COLS
        ],
        on=["actual", "trial_number"],
        validate="one_to_one"
    )

    assert len(df) == 130

    assert set(df["actual"]) == set(LETTERS)

    assert (
        df["actual"].value_counts() == 5
    ).all()

    assert set(df["orientation_id"]) == {
        "BOARD_FACE_VERTICAL"
    }

    assert set(df["sample_interval_ms"]) == {40}

    assert set(df["window_seconds"]) == {4}

    assert set(df["protocol_id"]) == {
        "MPU6050_100X6_40MS_4S"
    }

    X = df[SENSOR_COLS].to_numpy(
        dtype=np.float32
    ).reshape(-1, 100, 6)

    assert np.isfinite(X).all()

    p_rf = df[PROB_COLS].to_numpy(
        dtype=float
    )

    p_cnn = model.predict(X, verbose=0)

    for p in [p_rf, p_cnn]:

        assert p.shape == (130, 26)
        assert np.isfinite(p).all()
        assert (p >= 0).all()

        assert np.allclose(
            p.sum(axis=1), 1, atol=1e-5
        )

    rf_pred = CLASSES[p_rf.argmax(axis=1)]

    assert np.array_equal(
        rf_pred,
        df["rf_prediction"].to_numpy()
    )

    cnn_pred = CLASSES[
        p_cnn.argmax(axis=1)
    ]

    p_hybrid = (
        RF_WEIGHT * p_rf
        + CNN_WEIGHT * p_cnn
    )

    hybrid_pred = CLASSES[
        p_hybrid.argmax(axis=1)
    ]

    result = pd.DataFrame({
        "session": stamp,
        "actual": df["actual"],
        "trial_number": df["trial_number"],
        "rf_prediction": rf_pred,
        "cnn_prediction": cnn_pred,
        "hybrid_prediction": hybrid_pred,
        "rf_confidence": p_rf.max(axis=1),
        "cnn_confidence": p_cnn.max(axis=1),
        "hybrid_confidence": p_hybrid.max(axis=1)
    })

    for name in ["rf", "cnn", "hybrid"]:

        result[f"{name}_correct"] = (
            result[f"{name}_prediction"]
            == result["actual"]
        )

    for i, letter in enumerate(LETTERS):

        result[f"rf_prob_{letter}"] = p_rf[:, i]

        result[f"cnn_prob_{letter}"] = p_cnn[:, i]

        result[f"hybrid_prob_{letter}"] = (
            p_hybrid[:, i]
        )

    frames.append(result)

    print(f"\nSESSION {stamp}: PASS")

    for name in ["rf", "cnn", "hybrid"]:

        correct = result[f"{name}_correct"]

        print(
            f"{name.upper()}: "
            f"{correct.sum()}/{len(result)} "
            f"({100 * correct.mean():.2f}%)"
        )

data = pd.concat(frames, ignore_index=True)

print("\nFINAL MODEL COMPARISON")
print("=" * 65)

metrics = []

for name in ["rf", "cnn", "hybrid"]:

    correct = data[f"{name}_correct"]

    f1 = f1_score(
        data["actual"],
        data[f"{name}_prediction"],
        labels=LETTERS,
        average="macro",
        zero_division=0
    )

    metrics.append({
        "model": name,
        "correct": int(correct.sum()),
        "attempts": len(data),
        "accuracy_pct": 100 * correct.mean(),
        "macro_f1": f1
    })

summary = pd.DataFrame(metrics)

print(summary.round(4).to_string(index=False))

print("\nPER-LETTER COMPARISON")
print("=" * 65)

letter_table = data.groupby("actual")[
    ["rf_correct", "cnn_correct",
     "hybrid_correct"]
].mean() * 100

print(letter_table.round(2).to_string())

recovered = data[
    data["hybrid_correct"]
    & ~data["rf_correct"]
]

lost = data[
    ~data["hybrid_correct"]
    & data["rf_correct"]
]

print("\nRF ERRORS RECOVERED:", len(recovered))
print("RF CORRECT LOST:", len(lost))

print("\nHYBRID RECOVERED PREDICTIONS")

print(recovered[
    ["actual", "trial_number",
     "rf_prediction", "cnn_prediction",
     "hybrid_prediction"]
].to_string(index=False))

print("\nHYBRID CLASSIFICATION REPORT")
print("=" * 65)

report = classification_report(
    data["actual"],
    data["hybrid_prediction"],
    labels=LETTERS,
    zero_division=0
)

print(report)

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

OUT = (
    BASE / "vertical_hybrid"
    / f"fixed_90_10_{timestamp}"
)

OUT.mkdir(parents=True, exist_ok=False)

data.to_csv(
    OUT / "predictions.csv",
    index=False
)

summary.to_csv(
    OUT / "model_comparison.csv",
    index=False
)

letter_table.to_csv(
    OUT / "per_letter_comparison.csv"
)

pd.DataFrame(
    confusion_matrix(
        data["actual"],
        data["hybrid_prediction"],
        labels=LETTERS
    ),
    index=LETTERS,
    columns=LETTERS
).to_csv(OUT / "confusion_matrix.csv")

(OUT / "classification_report.txt").write_text(
    report
)

print("\nSaved results:", OUT)
print("Original models and data were NOT modified.")
print("FIXED HYBRID EVALUATION: COMPLETE")
