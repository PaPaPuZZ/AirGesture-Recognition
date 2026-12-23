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
from sklearn.metrics import f1_score, classification_report

parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    choices=["letters", "numbers"],
    required=True
)
args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[2]
TASK = args.task

if TASK != "letters":
    raise ValueError("Specialist supports letters only")


if TASK == "letters":
    CLASSES = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    PREFIX = "letters_A_Z_50ms"
    SESSION = "AZ50_FACE_VERTICAL"
    HYBRID_RUN = "grouped_fusion_20261216_011932"
    DTW_RUN = "experiment_20261216_142454"
else:
    CLASSES = np.array(list("0123456789"))
    PREFIX = "numbers_0_9_50ms"
    SESSION = "NUM50_FACE_VERTICAL"
    HYBRID_RUN = "grouped_fusion_20261216_012006"
    DTW_RUN = "experiment_20261216_133331"

N = len(CLASSES)

DATA = ROOT / "data" / TASK / "board_pose_study_50ms_4s"
BASE = ROOT / "results" / TASK / "board_pose_study_50ms_4s"

CNN = BASE / "vertical_cnn/epochs_60_seed_42"
HYBRID = BASE / "vertical_hybrid" / HYBRID_RUN
DTW = BASE / "vertical_dtw" / DTW_RUN

KEYS = ["session_id", "actual", "trial_number"]

COLS = [
    f"value_{t}_{c}"
    for t in range(80)
    for c in range(6)
]

PROBS = [f"prob_{c}" for c in CLASSES]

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

        require(len(files) == 1, str(files))

        path = files[0]

        df = pd.read_csv(
            path, dtype={"actual": str}
        )

        require(
            set(df["session_id"]) == {session}
            and set(df["orientation_id"]) ==
            {"BOARD_FACE_VERTICAL"},
            "Session or orientation mismatch"
        )

        require(
            set(df["protocol_id"]) ==
            {"MPU6050_80X6_50MS_4S"}
            and (df["sample_interval_ms"] == 50).all()
            and (df["window_seconds"] == 4).all(),
            "Protocol mismatch"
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

        hashes[str(path.relative_to(ROOT))] = (
            hashlib.sha256(path.read_bytes()).hexdigest()
        )

        frames.append(df)

    df = pd.concat(frames, ignore_index=True)

    X = df[COLS].to_numpy(dtype=np.float32)

    require(np.isfinite(X).all(), "Invalid sensor values")

    require(
        not pd.DataFrame(X).duplicated().any(),
        "Duplicate sensor recordings"
    )

    X = X.reshape(-1, 80, 6)

    require(
        not np.any(np.all(X[:, :, :3] == 0, axis=2)),
        "Zero acceleration samples"
    )

    require(
        not np.any(np.all(np.ptp(X, axis=1) == 0, axis=1)),
        "Frozen recordings"
    )

    return df, X, hashes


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

    return np.asarray(rows)


def saved_scores(df, path, prediction_col):
    saved = pd.read_csv(
        path,
        dtype={"actual": str, prediction_col: str}
    )

    require(len(saved) == len(df), "Row count mismatch")

    merged = df[KEYS].merge(
        saved[KEYS + [prediction_col] + PROBS],
        on=KEYS,
        validate="one_to_one",
        sort=False
    )

    require(
        merged[KEYS].reset_index(drop=True).equals(
            df[KEYS].reset_index(drop=True)
        ),
        "Prediction alignment failed"
    )

    p = merged[PROBS].to_numpy(dtype=float)

    require(
        p.shape == (len(df), N)
        and np.isfinite(p).all()
        and (p >= 0).all()
        and np.allclose(p.sum(axis=1), 1, atol=1e-5),
        "Invalid class scores"
    )

    require(
        np.array_equal(
            CLASSES[p.argmax(axis=1)],
            merged[prediction_col].to_numpy()
        ),
        "Saved prediction mismatch"
    )

    return p


def rf_scores(model, F):
    require(
        set(model.classes_) == set(CLASSES),
        "RF class mismatch"
    )

    order = [
        list(model.classes_).index(c)
        for c in CLASSES
    ]

    return model.predict_proba(F)[:, order]


def score(name, y, p):
    pred = CLASSES[p.argmax(axis=1)]

    return {
        "model": name,
        "correct": int((pred == y).sum()),
        "attempts": len(y),
        "accuracy_pct": 100 * (pred == y).mean(),
        "macro_f1": f1_score(
            y, pred,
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

train, X, hashes = load_sessions(train_ids)

cnn_manifest = json.loads(
    (CNN / "manifest.json").read_text()
)

dtw_manifest = json.loads(
    (DTW / "manifest.json").read_text()
)

config = json.loads(
    (HYBRID / "fusion_config.json").read_text()
)

require(
    cnn_manifest["training_hashes"] == hashes
    and dtw_manifest["training_hashes"] == hashes,
    "Training dataset hash mismatch"
)

require(
    cnn_manifest["classes"] == CLASSES.tolist()
    and dtw_manifest["classes"] == CLASSES.tolist()
    and config["classes"] == CLASSES.tolist(),
    "Class mismatch"
)

require(
    np.isclose(config["RF_weight"], 0.9)
    and np.isclose(config["CNN_weight"], 0.1),
    "Unexpected baseline weights"
)

print("\nTRAINING DATA VALIDATION: PASS")

F = features(X)
y = train["actual"].to_numpy()
groups = train["session_id"].to_numpy()

cnn_oof = saved_scores(
    train,
    CNN / "session_holdout_predictions.csv",
    "prediction"
)

dtw_oof = saved_scores(
    train,
    DTW / "session_holdout_predictions.csv",
    "prediction"
)

rf_oof = np.zeros((len(train), N))

print("\nRECONSTRUCTING RF HOLDOUT PROBABILITIES")

for fold, (tr, te) in enumerate(
    LeaveOneGroupOut().split(F, y, groups), 1
):
    rf = RandomForestClassifier(
        n_estimators=1600,
        random_state=42,
        n_jobs=-1
    )

    rf.fit(F[tr], y[tr])
    rf_oof[te] = rf_scores(rf, F[te])

    print(
        score(f"RF fold {fold}", y[te], rf_oof[te])
    )

hybrid_oof = 0.9 * rf_oof + 0.1 * cnn_oof

expected_grouped = {
    "letters": 356,
    "numbers": 147
}[TASK]

require(
    (CLASSES[hybrid_oof.argmax(axis=1)] == y).sum()
    == expected_grouped,
    "Original hybrid holdout accuracy not reproduced"
)

print("\nGROUPED ENSEMBLE WEIGHT SELECTION")

rows = []

for w in np.linspace(0, 1, 21):

    p = (1-w) * hybrid_oof + w * dtw_oof

    row = score("Ensemble", y, p)

    row["DTW_weight"] = round(float(w), 2)
    row["RF_weight"] = round(float((1-w)*0.9), 4)
    row["CNN_weight"] = round(float((1-w)*0.1), 4)

    rows.append(row)

weights = pd.DataFrame(rows).sort_values(
    ["accuracy_pct", "macro_f1", "DTW_weight"],
    ascending=[False, False, True]
)

print(weights.round(4).to_string(index=False))

best = weights.iloc[0]
w = float(best["DTW_weight"])

print("\nSELECTED ENSEMBLE WEIGHTS")
print("RF:", round((1-w)*0.9, 4))
print("CNN:", round((1-w)*0.1, 4))
print("DTW:", w)


# Preserve the established alphabetical ensemble.

require(
    np.isclose(w, 0.25),
    "Original ensemble weighting not reproduced"
)

ensemble_oof = (
    0.75 * hybrid_oof
    + 0.25 * dtw_oof
)

require(
    (CLASSES[ensemble_oof.argmax(axis=1)] == y).sum()
    == 362,
    "Ensemble holdout baseline not reproduced"
)

BIGRU = BASE / "vertical_bigru/epochs_60_seed_42"

bigru_manifest = json.loads(
    (BIGRU / "manifest.json").read_text()
)

require(
    bigru_manifest["training_hashes"] == hashes,
    "BiGRU training data hash mismatch"
)

require(
    bigru_manifest["classes"] == CLASSES.tolist(),
    "BiGRU class mismatch"
)

bigru_oof = saved_scores(
    train,
    BIGRU / "session_holdout_predictions.csv",
    "prediction"
)

SPECIAL = ["D", "P", "R"]


def score_margin(p):

    top = np.sort(p, axis=1)[:, -2:]

    return top[:, 1] - top[:, 0]


def route_specialist(
    ensemble,
    bigru,
    ensemble_threshold,
    bigru_threshold
):

    e_pred = CLASSES[ensemble.argmax(axis=1)]
    b_pred = CLASSES[bigru.argmax(axis=1)]

    e_margin = score_margin(ensemble)
    b_margin = score_margin(bigru)

    mask = (
        np.isin(e_pred, SPECIAL)
        & np.isin(b_pred, SPECIAL)
        & (e_pred != b_pred)
        & (e_margin <= ensemble_threshold)
        & (b_margin >= bigru_threshold)
    )

    result = ensemble.copy()

    result[mask] = bigru[mask]

    return result, mask


# Include an explicit no-override baseline.

configs = [{
    "ensemble_threshold": -1.0,
    "bigru_threshold": 1.0
}]

for e in [0.05, 0.10, 0.15, 0.20,
          0.30, 0.40, 0.50, 1.00]:

    for b in [0.00, 0.05, 0.10, 0.20,
              0.30, 0.50]:

        configs.append({
            "ensemble_threshold": e,
            "bigru_threshold": b
        })

rows = []

baseline_pred = CLASSES[
    ensemble_oof.argmax(axis=1)
]

baseline_correct = baseline_pred == y

group_mask = np.isin(y, SPECIAL)

for cfg in configs:

    p, mask = route_specialist(
        ensemble_oof,
        bigru_oof,
        cfg["ensemble_threshold"],
        cfg["bigru_threshold"]
    )

    pred = CLASSES[p.argmax(axis=1)]
    correct = pred == y

    row = score("Specialist", y, p)

    row.update(cfg)

    row["switches"] = int(mask.sum())

    row["DPR_accuracy"] = (
        100 * correct[group_mask].mean()
    )

    row["recovered"] = int(
        (correct & ~baseline_correct).sum()
    )

    row["lost"] = int(
        (~correct & baseline_correct).sum()
    )

    rows.append(row)

specialist_table = pd.DataFrame(rows)

specialist_table = specialist_table.sort_values(
    ["accuracy_pct", "macro_f1", "switches"],
    ascending=[False, False, True]
)

print("\nSPECIALIST GROUPED SELECTION")
print(
    specialist_table.head(15)
    .round(4)
    .to_string(index=False)
)

best_specialist = specialist_table.iloc[0]

E_THRESHOLD = float(
    best_specialist["ensemble_threshold"]
)

B_THRESHOLD = float(
    best_specialist["bigru_threshold"]
)

print("\nSELECTED SPECIALIST RULE")
print("Ensemble margin threshold:", E_THRESHOLD)
print("BiGRU margin threshold:", B_THRESHOLD)
print("Grouped accuracy:",
      best_specialist["accuracy_pct"])
print("Grouped switches:",
      int(best_specialist["switches"]))


# Freeze weights before evaluating certification.

test, X_test, test_hashes = load_sessions(test_ids)

require(
    dtw_manifest["test_hashes"] == test_hashes,
    "Certification dataset hash mismatch"
)

require(
    not pd.DataFrame(np.concatenate([
        X.reshape(-1, 480),
        X_test.reshape(-1, 480)
    ])).duplicated().any(),
    "Duplicate training/test recordings"
)

Y = test["actual"].to_numpy()

with open(HYBRID / "random_forest.pkl", "rb") as f:
    rf = pickle.load(f)

P_RF = rf_scores(rf, features(X_test))

P_CNN = saved_scores(
    test,
    CNN / "certification/predictions.csv",
    "prediction"
)

P_DTW = saved_scores(
    test,
    DTW / "paired_predictions.csv",
    "DTW"
)

P_HYBRID = 0.9 * P_RF + 0.1 * P_CNN

baseline = pd.read_csv(
    HYBRID / "certification_predictions.csv",
    dtype={"actual": str, "Hybrid": str}
)

check = test[KEYS].merge(
    baseline[KEYS + ["Hybrid"]],
    on=KEYS,
    validate="one_to_one"
)

require(
    len(check) == len(test)
    and np.array_equal(
        check["Hybrid"].to_numpy(),
        CLASSES[P_HYBRID.argmax(axis=1)]
    ),
    "Hybrid baseline reproduction failed"
)

print("\nBASELINE REPRODUCTION: PASS")

P_ENSEMBLE = (1-w)*P_HYBRID + w*P_DTW


P_BIGRU = saved_scores(
    test,
    BIGRU / "certification/predictions.csv",
    "prediction"
)

require(
    (CLASSES[P_BIGRU.argmax(axis=1)] == Y).sum()
    == 216,
    "BiGRU certification baseline not reproduced"
)

require(
    (CLASSES[P_ENSEMBLE.argmax(axis=1)] == Y).sum()
    == 249,
    "Ensemble certification baseline not reproduced"
)

P_SPECIALIST, specialist_mask = route_specialist(
    P_ENSEMBLE,
    P_BIGRU,
    E_THRESHOLD,
    B_THRESHOLD
)



models = {
    "Random Forest": P_RF,
    "CNN": P_CNN,
    "DTW": P_DTW,
    "Hybrid": P_HYBRID,
    "Ensemble": P_ENSEMBLE,
    "BiGRU": P_BIGRU,
    "Specialist": P_SPECIALIST
}

results = pd.DataFrame([
    score(name, Y, p)
    for name, p in models.items()
])

print("\nFINAL SEVEN-MODEL COMPARISON")
print(results.round(4).to_string(index=False))

predictions = test[KEYS].copy()

for name, p in models.items():

    predictions[name] = CLASSES[p.argmax(axis=1)]

    predictions[name + "_correct"] = (
        predictions[name] == predictions["actual"]
    )

per_character = predictions.groupby("actual")[
    [name + "_correct" for name in models]
].mean() * 100

print("\nPER-CHARACTER COMPARISON")
print(per_character.round(2).to_string())

recovered = predictions[
    predictions["Ensemble_correct"]
    & ~predictions["Hybrid_correct"]
]

lost = predictions[
    ~predictions["Ensemble_correct"]
    & predictions["Hybrid_correct"]
]

print("\nHYBRID ERRORS RECOVERED:", len(recovered))
print("HYBRID CORRECT LOST:", len(lost))

print("\nRECOVERED GESTURES")
print(recovered[
    KEYS + ["Hybrid", "DTW", "Ensemble"]
].to_string(index=False))

print("\nNEW ERRORS")
print(lost[
    KEYS + ["Hybrid", "DTW", "Ensemble"]
].to_string(index=False))

report = classification_report(
    Y,
    predictions["Ensemble"],
    labels=CLASSES,
    zero_division=0
)

print("\nENSEMBLE CLASSIFICATION REPORT")
print(report)

OUT = BASE / "vertical_specialist" / (
    "experiment_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

weights.to_csv(
    OUT / "grouped_weight_selection.csv",
    index=False
)

results.to_csv(
    OUT / "certification_metrics.csv",
    index=False
)

predictions.to_csv(
    OUT / "paired_predictions.csv",
    index=False
)

per_character.to_csv(
    OUT / "per_character_accuracy.csv"
)

(OUT / "classification_report.txt").write_text(report)

(OUT / "ensemble_config.json").write_text(
    json.dumps({
        "task": TASK,
        "classes": CLASSES.tolist(),
        "RF_weight": round((1-w)*0.9, 4),
        "CNN_weight": round((1-w)*0.1, 4),
        "DTW_weight": w,
        "RF_model": str(
            (HYBRID / "random_forest.pkl").relative_to(ROOT)
        ),
        "CNN_model": str(
            (CNN / "vertical_cnn.keras").relative_to(ROOT)
        ),
        "DTW_model": str(
            (DTW / "dtw_model.npz").relative_to(ROOT)
        ),
        "training_hashes": hashes,
        "test_hashes": test_hashes
    }, indent=2)
)



predictions["specialist_override"] = specialist_mask

specialist_recovered = predictions[
    predictions["Specialist_correct"]
    & ~predictions["Ensemble_correct"]
]

specialist_lost = predictions[
    ~predictions["Specialist_correct"]
    & predictions["Ensemble_correct"]
]

print("\nSPECIALIST EVALUATION SUMMARY")

print(
    "Overrides:",
    int(specialist_mask.sum())
)

print(
    "Ensemble errors recovered:",
    len(specialist_recovered)
)

print(
    "Ensemble correct predictions lost:",
    len(specialist_lost)
)

print("\nRECOVERED BY SPECIALIST")

print(
    specialist_recovered[
        KEYS + ["Ensemble", "BiGRU", "Specialist"]
    ].to_string(index=False)
)

print("\nNEW SPECIALIST ERRORS")

print(
    specialist_lost[
        KEYS + ["Ensemble", "BiGRU", "Specialist"]
    ].to_string(index=False)
)

print("\nD-P-R RECALL COMPARISON")

print(
    per_character.loc[
        SPECIAL,
        [
            "Ensemble_correct",
            "BiGRU_correct",
            "Specialist_correct"
        ]
    ].to_string()
)

specialist_report = classification_report(
    Y,
    predictions["Specialist"],
    labels=CLASSES,
    zero_division=0
)

print("\nSPECIALIST CLASSIFICATION REPORT")
print(specialist_report)

specialist_table.to_csv(
    OUT / "specialist_rule_selection.csv",
    index=False
)

predictions.to_csv(
    OUT / "paired_predictions.csv",
    index=False
)

(OUT / "specialist_report.txt").write_text(
    specialist_report
)

(OUT / "specialist_config.json").write_text(
    json.dumps({
        "enabled": E_THRESHOLD >= 0,
        "task": "letters",
        "specialist_classes": SPECIAL,
        "ensemble_threshold": E_THRESHOLD,
        "bigru_threshold": B_THRESHOLD,
        "bigru_model": str(
            (BIGRU / "vertical_bigru.keras")
            .relative_to(ROOT)
        ),
        "RF_weight": 0.675,
        "CNN_weight": 0.075,
        "DTW_weight": 0.25,
        "training_hashes": hashes,
        "test_hashes": test_hashes
    }, indent=2)
)

print("\nSPECIALIST EXPERIMENT: COMPLETE")


print("\nSaved:", OUT)
print("Original models and datasets were NOT modified.")
print("BASELINE AND SPECIALIST EVALUATION: COMPLETE")
