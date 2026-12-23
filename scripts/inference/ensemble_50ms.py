from pathlib import Path
import json
import hashlib
import pickle

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]

SENSOR_COLS = [
    f"value_{t}_{c}"
    for t in range(80)
    for c in range(6)
]


def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def validate_recording(recording):

    X = np.asarray(recording, dtype=np.float64)

    if X.shape != (80, 6):
        raise ValueError("Expected 80 x 6 sensor input")

    if not np.isfinite(X).all():
        raise ValueError("Nonfinite sensor readings")

    if np.any(np.all(X[:, :3] == 0, axis=1)):
        raise ValueError("Zero acceleration samples")

    if np.all(np.ptp(X, axis=0) == 0):
        raise ValueError("Frozen sensor recording")

    return X


def rf_features(recording):

    values = []

    for segment in np.array_split(
        recording.astype(np.float32), 4
    ):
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

    return np.asarray(values).reshape(1, 216)


def dtw_distances(query, templates, window):

    count, steps, channels = templates.shape

    prev = np.full(
        (count, steps + 1), np.inf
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
                np.minimum(
                    prev[:, j],
                    curr[:, j-1]
                ),
                prev[:, j-1]
            )

        prev = curr

    return np.sqrt(prev[:, steps] / steps)


class GestureEnsemble:

    def __init__(self, config_path):

        self.config_path = Path(config_path)

        self.config = json.loads(
            self.config_path.read_text()
        )

        self.classes = np.asarray(
            self.config["classes"]
        )

        self.weights = np.array([
            self.config["RF_weight"],
            self.config["CNN_weight"],
            self.config["DTW_weight"]
        ])

        if (
            np.any(self.weights < 0)
            or not np.isclose(self.weights.sum(), 1)
        ):
            raise ValueError("Invalid fusion weights")

        self.model_paths = {
            key: ROOT / self.config[key]
            for key in [
                "RF_model",
                "CNN_model",
                "DTW_model"
            ]
        }

        for path in self.model_paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)

        # Load only our own trusted local model files.
        with open(self.model_paths["RF_model"], "rb") as f:
            self.rf = pickle.load(f)

        self.cnn = tf.keras.models.load_model(
            self.model_paths["CNN_model"],
            compile=False
        )

        with np.load(
            self.model_paths["DTW_model"],
            allow_pickle=False
        ) as dtw:

            self.templates = dtw["templates"]
            self.labels = dtw["labels"].astype(str)
            self.mean = dtw["mean"]
            self.std = dtw["std"]
            self.window = int(dtw["window"])
            self.k = int(dtw["k"])

            if not np.array_equal(
                dtw["classes"], self.classes
            ):
                raise ValueError("DTW class mismatch")

        if set(self.rf.classes_) != set(self.classes):
            raise ValueError("RF class mismatch")

        self.rf_order = [
            list(self.rf.classes_).index(c)
            for c in self.classes
        ]

        if self.cnn.input_shape[1:] != (80, 6):
            raise ValueError("CNN input shape mismatch")

        if self.cnn.output_shape[-1] != len(self.classes):
            raise ValueError("CNN output shape mismatch")

    def predict(self, recording):

        X = validate_recording(recording)

        p_rf = self.rf.predict_proba(
            rf_features(X)
        )[0, self.rf_order]

        p_cnn = np.asarray(
            self.cnn(
                X.astype(np.float32)[None, :, :],
                training=False
            )
        )[0]

        query = (X - self.mean) / self.std

        distances = dtw_distances(
            query,
            self.templates,
            self.window
        )

        order = np.argsort(
            distances,
            kind="stable"
        )[:self.k]

        neighbors = self.labels[order]

        votes = 1.0 / np.maximum(
            distances[order], 1e-8
        )

        p_dtw = np.array([
            votes[neighbors == c].sum()
            for c in self.classes
        ])

        p_dtw /= p_dtw.sum()

        components = np.stack([
            p_rf, p_cnn, p_dtw
        ])

        if (
            not np.isfinite(components).all()
            or np.any(components < 0)
            or not np.allclose(
                components.sum(axis=1), 1,
                atol=1e-5
            )
        ):
            raise ValueError("Invalid model scores")

        scores = self.weights @ components

        ranked = np.argsort(-scores, kind="stable")

        return {
            "prediction": str(
                self.classes[ranked[0]]
            ),
            "score": float(scores[ranked[0]]),
            "margin": float(
                scores[ranked[0]]
                - scores[ranked[1]]
            ),
            "top_3": [
                (
                    str(self.classes[i]),
                    float(scores[i])
                )
                for i in ranked[:3]
            ],
            "rf_prediction": str(
                self.classes[p_rf.argmax()]
            ),
            "cnn_prediction": str(
                self.classes[p_cnn.argmax()]
            ),
            "dtw_prediction": str(
                self.classes[p_dtw.argmax()]
            )
        }
