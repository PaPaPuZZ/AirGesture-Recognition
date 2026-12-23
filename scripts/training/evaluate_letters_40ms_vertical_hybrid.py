from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

COLS = [
    f"value_{t}_{c}"
    for t in range(100)
    for c in range(6)
]

ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "results/letters/board_pose_study_40ms"

CNN_DIR = BASE / "vertical_cnn/epochs_60_seed_42"

CERT_DIR = BASE / "vertical_multisession/certification"

STAMPS = [
    "20261212_181756",
    "20261212_192604"
]

model = tf.keras.models.load_model(
    CNN_DIR / "letters_vertical_cnn.keras",
    compile=False
)

frames = []
rf_probs = []
cnn_probs = []

print("\nHYBRID MODEL DATA VALIDATION")
print("=" * 65)

for stamp in STAMPS:

    prefix = f"letters_A_Z_40ms_vertical_{stamp}"

    raw = pd.read_csv(
        CERT_DIR / f"{prefix}_raw.csv"
    )

    rf = pd.read_csv(
        CERT_DIR / f"{prefix}_results.csv"
    )

    rf = rf.rename(
        columns={"prediction": "rf_prediction"}
    )

    prob_cols = [
        f"prob_{letter}" for letter in LETTERS
    ]

    assert len(raw) == 130
    assert len(rf) == 130

    df = raw.merge(
        rf[
            ["actual", "trial_number", "rf_prediction"]
            + prob_cols
        ],
        on=["actual", "trial_number"],
        validate="one_to_one"
    )

    assert len(df) == 130
    assert set(df["orientation_id"]) == {
        "BOARD_FACE_VERTICAL"
    }
    assert set(df["sample_interval_ms"]) == {40}
    assert set(df["window_seconds"]) == {4}
    assert set(df["protocol_id"]) == {
        "MPU6050_100X6_40MS_4S"
    }
    assert set(df["actual"]) == set(LETTERS)
    assert (df["actual"].value_counts() == 5).all()

    X = df[COLS].to_numpy(
        dtype=np.float32
    ).reshape(-1, 100, 6)

    assert np.isfinite(X).all()

    p_rf = df[prob_cols].to_numpy(dtype=float)

    p_cnn = model.predict(X, verbose=0)

    for p in [p_rf, p_cnn]:
        assert p.shape == (130, 26)
        assert np.isfinite(p).all()
        assert (p >= 0).all()
        assert np.allclose(
            p.sum(axis=1), 1, atol=1e-5
        )

    reconstructed_rf = np.array(LETTERS)[
        p_rf.argmax(axis=1)
    ]

    assert np.array_equal(
        reconstructed_rf,
        df["rf_prediction"].to_numpy()
    ), "RF prediction alignment failed"

    frames.append(
        pd.DataFrame({
            "actual": df["actual"],
            "trial_number": df["trial_number"],
            "session": stamp
        })
    )

    rf_probs.append(p_rf)
    cnn_probs.append(p_cnn)

    print(f"Session {stamp}: PASS")

data = pd.concat(frames, ignore_index=True)

P_RF = np.concatenate(rf_probs)
P_CNN = np.concatenate(cnn_probs)

Y = data["actual"].to_numpy()
classes = np.array(LETTERS)

rf_pred = classes[P_RF.argmax(axis=1)]
cnn_pred = classes[P_CNN.argmax(axis=1)]

assert len(Y) == 260

# Verify both models reproduce the original predictions.
saved = pd.read_csv(
    CNN_DIR / "paired_replay_predictions.csv",
    dtype={"session": str}
)

check = data.merge(
    saved[
        ["session", "actual", "trial_number",
         "prediction", "rf_prediction"]
    ],
    on=["session", "actual", "trial_number"],
    validate="one_to_one"
)

assert len(check) == 260
assert np.array_equal(
    check["prediction"].to_numpy(), cnn_pred
), "CNN replay differs from the saved results"

assert np.array_equal(
    check["rf_prediction"].to_numpy(), rf_pred
), "RF replay differs from the saved results"

print("\nBASELINE REPRODUCTION")
print("=" * 65)

print("Random Forest:", (rf_pred == Y).sum(), "/ 260")
print("CNN:", (cnn_pred == Y).sum(), "/ 260")

assert (rf_pred == Y).sum() == 234
assert (cnn_pred == Y).sum() == 225

print("BASELINE REPRODUCTION: PASS")

rows = []

print("\nEXPLORATORY PROBABILITY FUSION")
print("=" * 65)

for w_rf in [1.0, 0.9, 0.8, 0.7, 0.6,
             0.5, 0.4, 0.3, 0.2, 0.1, 0.0]:

    w_cnn = 1 - w_rf

    fused = w_rf * P_RF + w_cnn * P_CNN

    pred = classes[fused.argmax(axis=1)]

    correct = pred == Y

    recovered = (
        correct & (rf_pred != Y)
    ).sum()

    lost = (
        ~correct & (rf_pred == Y)
    ).sum()

    session1 = data["session"] == STAMPS[0]
    session2 = data["session"] == STAMPS[1]

    rows.append({
        "RF_weight": w_rf,
        "CNN_weight": round(w_cnn, 2),
        "correct": int(correct.sum()),
        "accuracy_pct": 100 * correct.mean(),
        "macro_f1": f1_score(
            Y, pred, labels=LETTERS,
            average="macro", zero_division=0
        ),
        "test_1_pct": 100 * correct[session1].mean(),
        "test_2_pct": 100 * correct[session2].mean(),
        "RF_errors_recovered": int(recovered),
        "RF_correct_lost": int(lost)
    })

summary = pd.DataFrame(rows)

print(summary.round(4).to_string(index=False))

# Primary configuration fixed before inspecting results.
PRIMARY_RF_WEIGHT = 0.8

P_HYBRID = (
    PRIMARY_RF_WEIGHT * P_RF
    + (1 - PRIMARY_RF_WEIGHT) * P_CNN
)

hybrid_pred = classes[
    P_HYBRID.argmax(axis=1)
]

data["rf_prediction"] = rf_pred
data["cnn_prediction"] = cnn_pred
data["hybrid_prediction"] = hybrid_pred

data["rf_correct"] = rf_pred == Y
data["cnn_correct"] = cnn_pred == Y
data["hybrid_correct"] = hybrid_pred == Y

print("\nPRIMARY HYBRID: RF 80% / CNN 20%")
print("=" * 65)

print("Correct:", data["hybrid_correct"].sum(), "/ 260")

print(
    "Accuracy:",
    accuracy_score(Y, hybrid_pred) * 100
)

print("\nPER-LETTER COMPARISON")
print("=" * 65)

letter_table = data.groupby("actual")[
    ["rf_correct", "cnn_correct", "hybrid_correct"]
].mean() * 100

print(letter_table.round(2).to_string())

print("\nHYBRID CLASSIFICATION REPORT")
print("=" * 65)

print(classification_report(
    Y, hybrid_pred,
    labels=LETTERS,
    zero_division=0
))

print("\nPRIMARY HYBRID RECOVERED RF ERRORS")

print(data.loc[
    data.hybrid_correct & ~data.rf_correct,
    ["session", "actual", "trial_number",
     "rf_prediction", "cnn_prediction",
     "hybrid_prediction"]
].to_string(index=False))

OUT = BASE / "vertical_hybrid" / "fusion_baseline"

OUT.mkdir(parents=True, exist_ok=False)

summary.to_csv(
    OUT / "hybrid_weight_comparison.csv",
    index=False
)

data.to_csv(
    OUT / "hybrid_predictions.csv",
    index=False
)

letter_table.to_csv(
    OUT / "hybrid_per_letter.csv"
)

pd.DataFrame(
    confusion_matrix(
        Y, hybrid_pred, labels=LETTERS
    ),
    index=LETTERS,
    columns=LETTERS
).to_csv(OUT / "hybrid_confusion.csv")

print("\nResults saved:", OUT)
print("Original models and datasets were NOT modified.")
print("HYBRID EVALUATION: COMPLETE")
