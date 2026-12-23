from pathlib import Path
import argparse
import json
import hashlib

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import LeaveOneGroupOut

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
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

parser.add_argument(
    "--mode",
    choices=["train", "test"],
    default="train"
)

args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[2]

TASK = args.task
EPOCHS = 60
SEED = 42

if TASK == "letters":
    CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    PREFIX = "letters_A_Z_50ms"
    SESSION_PREFIX = "AZ50_FACE_VERTICAL"
else:
    CLASSES = list("0123456789")
    PREFIX = "numbers_0_9_50ms"
    SESSION_PREFIX = "NUM50_FACE_VERTICAL"

N_CLASSES = len(CLASSES)

DATA = (
    ROOT / "data" / TASK
    / "board_pose_study_50ms_4s"
)

OUT = (
    ROOT / "results" / TASK
    / "board_pose_study_50ms_4s"
    / "vertical_cnn_lstm"
    / "epochs_60_seed_42"
)

COLS = [
    f"value_{t}_{c}"
    for t in range(80)
    for c in range(6)
]

def require(condition, message):
    if not condition:
        raise ValueError(message)

def load_session(session_id):

    files = list(DATA.glob(
        f"{PREFIX}_*_{session_id}_BOARD_FACE_VERTICAL.csv"
    ))

    require(
        len(files) == 1,
        f"Expected one file for {session_id}: {files}"
    )

    path = files[0]

    df = pd.read_csv(
        path,
        dtype={"actual": str}
    )

    require(
        set(df["session_id"]) == {session_id},
        "Incorrect session metadata"
    )

    require(
        set(df["orientation_id"]) == {
            "BOARD_FACE_VERTICAL"
        },
        "Incorrect orientation"
    )

    require(
        set(df["protocol_id"]) == {
            "MPU6050_80X6_50MS_4S"
        },
        "Incorrect acquisition protocol"
    )

    require(
        (df["sample_interval_ms"] == 50).all(),
        "Expected 50 ms sampling"
    )

    require(
        (df["window_seconds"] == 4).all(),
        "Expected four-second window"
    )

    require(
        len(df) == N_CLASSES * 5,
        "Incorrect number of recordings"
    )

    require(
        set(df["actual"]) == set(CLASSES),
        "Incorrect character labels"
    )

    require(
        (df["actual"].value_counts() == 5).all(),
        "Expected five samples per character"
    )

    require(
        not df.duplicated(
            ["actual", "trial_number"]
        ).any(),
        "Duplicate trial identifiers"
    )

    sensor_cols = [
        c for c in df.columns
        if c.startswith("value_")
    ]

    require(
        set(sensor_cols) == set(COLS),
        "Expected exactly 480 sensor columns"
    )

    values = df[COLS].to_numpy(
        dtype=np.float32
    )

    require(
        np.isfinite(values).all(),
        "Invalid sensor values"
    )

    require(
        not pd.DataFrame(values).duplicated().any(),
        "Duplicate sensor recordings"
    )

    X = values.reshape(-1, 80, 6)

    y = np.array([
        CLASSES.index(label)
        for label in df["actual"]
    ])

    print(
        f"{session_id}: PASS | "
        f"recordings={len(df)}"
    )

    return df, X, y, path



def build_model(X, seed):

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    norm = tf.keras.layers.Normalization(
        axis=-1
    )

    norm.adapt(X)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(80, 6)),
        norm,

        tf.keras.layers.Conv1D(
            32, 5, activation="relu"
        ),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dense(
            32, activation="relu"
        ),
        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(
            N_CLASSES,
            activation="softmax"
        )
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print(
        "TRAINABLE PARAMETERS:",
        sum(
            int(np.prod(v.shape))
            for v in model.trainable_weights
        )
    )

    return model


def report(name, y, probabilities, folder):

    pred = probabilities.argmax(axis=1)

    accuracy = accuracy_score(y, pred)

    balanced = balanced_accuracy_score(
        y, pred
    )

    macro_f1 = f1_score(
        y, pred,
        labels=np.arange(N_CLASSES),
        average="macro",
        zero_division=0
    )

    result = {
        "evaluation": name,
        "correct": int((pred == y).sum()),
        "attempts": len(y),
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "macro_f1": macro_f1
    }

    print(
        f"{name}: "
        f"{result['correct']}/{len(y)} | "
        f"accuracy={accuracy:.4f} | "
        f"macro F1={macro_f1:.4f}"
    )

    text = classification_report(
        y, pred,
        labels=np.arange(N_CLASSES),
        target_names=CLASSES,
        zero_division=0
    )

    (folder / f"{name}_report.txt").write_text(
        text
    )

    pd.DataFrame(
        confusion_matrix(
            y, pred,
            labels=np.arange(N_CLASSES)
        ),
        index=CLASSES,
        columns=CLASSES
    ).to_csv(folder / f"{name}_confusion.csv")

    return result


def predictions(df, probabilities):

    result = df[
        ["session_id", "actual", "trial_number"]
    ].copy()

    result["prediction"] = [
        CLASSES[i]
        for i in probabilities.argmax(axis=1)
    ]

    result["correct"] = (
        result["actual"] == result["prediction"]
    )

    result["confidence"] = probabilities.max(
        axis=1
    )

    probs = pd.DataFrame(
        probabilities,
        columns=[
            f"prob_{c}" for c in CLASSES
        ]
    )

    return pd.concat(
        [result.reset_index(drop=True), probs],
        axis=1
    )


# Load the three designated training sessions.

sessions = [
    f"{SESSION_PREFIX}_{i:02d}"
    for i in range(1, 4)
]

loaded = [
    load_session(s)
    for s in sessions
]

df = pd.concat(
    [item[0] for item in loaded],
    ignore_index=True
)

X = np.concatenate(
    [item[1] for item in loaded]
)

y = np.concatenate(
    [item[2] for item in loaded]
)

groups = df["session_id"].to_numpy()

require(
    len(set(groups)) == 3,
    "Expected three independent sessions"
)

flat = X.reshape(-1, 480)

require(
    not pd.DataFrame(flat).duplicated().any(),
    "Duplicate recordings across sessions"
)

hashes = {
    str(item[3].relative_to(ROOT)):
    hashlib.sha256(item[3].read_bytes()).hexdigest()
    for item in loaded
}

print("\nDATASET VALIDATION: PASS")
print("Task:", TASK)
print("Training shape:", X.shape)
print("Classes:", N_CLASSES)
print("Sessions:", len(set(groups)))


if args.mode == "train":

    OUT.mkdir(parents=True, exist_ok=False)

    oof = np.zeros(
        (len(y), N_CLASSES),
        dtype=np.float32
    )

    metrics = []

    print("\nSESSION-HELD-OUT TRAINING")

    for fold, (tr, te) in enumerate(
        LeaveOneGroupOut().split(X, y, groups),
        start=1
    ):

        print(
            f"\nFold {fold}: "
            f"held out {groups[te[0]]}"
        )

        model = build_model(
            X[tr], SEED + fold
        )

        history = model.fit(
            X[tr], y[tr],
            epochs=EPOCHS,
            batch_size=16,
            verbose=0
        )

        pd.DataFrame(history.history).to_csv(
            OUT / f"fold_{fold}_history.csv",
            index=False
        )

        oof[te] = model.predict(
            X[te], verbose=0
        )

        metrics.append(
            report(
                f"fold_{fold}",
                y[te],
                oof[te],
                OUT
            )
        )

    metrics.append(
        report(
            "session_holdout",
            y, oof, OUT
        )
    )

    predictions(df, oof).to_csv(
        OUT / "session_holdout_predictions.csv",
        index=False
    )

    print("\nFINAL MODEL TRAINING")

    model = build_model(X, SEED)

    history = model.fit(
        X, y,
        epochs=EPOCHS,
        batch_size=16,
        verbose=0
    )

    pd.DataFrame(history.history).to_csv(
        OUT / "final_training_history.csv",
        index=False
    )

    model.save(OUT / "vertical_cnn_lstm.keras")

    restored = tf.keras.models.load_model(
        OUT / "vertical_cnn_lstm.keras",
        compile=False
    )

    np.testing.assert_allclose(
        model.predict(X[:5], verbose=0),
        restored.predict(X[:5], verbose=0),
        rtol=1e-5,
        atol=1e-6
    )

    pd.DataFrame(metrics).to_csv(
        OUT / "training_metrics.csv",
        index=False
    )

    manifest = {
        "task": TASK,
        "classes": CLASSES,
        "epochs": EPOCHS,
        "seed": SEED,
        "tensorflow": tf.__version__,
        "training_hashes": hashes,
        "input_shape": [80, 6]
    }

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("\nMODEL SAVING AND RELOADING: PASS")
    print("TRAINING COMPLETE")
    print("Saved:", OUT)

else:

    manifest = json.loads(
        (OUT / "manifest.json").read_text()
    )

    require(
        manifest["training_hashes"] == hashes,
        "Training datasets changed since model training"
    )

    require(
        manifest["classes"] == CLASSES,
        "Model class mismatch"
    )

    model = tf.keras.models.load_model(
        OUT / "vertical_cnn_lstm.keras",
        compile=False
    )

    test_sessions = [
        f"{SESSION_PREFIX}_TEST_01",
        f"{SESSION_PREFIX}_TEST_02"
    ]

    tests = [
        load_session(s)
        for s in test_sessions
    ]

    test_df = pd.concat(
        [item[0] for item in tests],
        ignore_index=True
    )

    test_X = np.concatenate(
        [item[1] for item in tests]
    )

    test_y = np.concatenate(
        [item[2] for item in tests]
    )

    combined = np.concatenate([
        X.reshape(-1, 480),
        test_X.reshape(-1, 480)
    ])

    require(
        not pd.DataFrame(combined).duplicated().any(),
        "Duplicate training or test recordings"
    )

    CERT = OUT / "certification"

    CERT.mkdir(parents=True, exist_ok=False)

    metrics = []

    print("\nFRESH CERTIFICATION RESULTS")

    probability = model.predict(
        test_X, verbose=0
    )

    for session in test_sessions:

        mask = (
            test_df["session_id"].to_numpy()
            == session
        )

        metrics.append(
            report(
                session,
                test_y[mask],
                probability[mask],
                CERT
            )
        )

    metrics.append(
        report(
            "certification_combined",
            test_y,
            probability,
            CERT
        )
    )

    predictions(
        test_df, probability
    ).to_csv(
        CERT / "predictions.csv",
        index=False
    )

    pd.DataFrame(metrics).to_csv(
        CERT / "metrics.csv",
        index=False
    )

    print("\nFINAL CERTIFICATION COMPARISON")

    print(
        pd.DataFrame(metrics).to_string(
            index=False
        )
    )

    print("\nPER-CHARACTER CLASSIFICATION REPORT")

    print(classification_report(
        test_y,
        probability.argmax(axis=1),
        labels=np.arange(N_CLASSES),
        target_names=CLASSES,
        zero_division=0
    ))

    print("\nCERTIFICATION COMPLETE")
    print("Model and training data were not modified.")
    print("Saved:", CERT)

