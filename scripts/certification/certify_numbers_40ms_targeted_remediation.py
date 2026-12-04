#!/usr/bin/env python3
"""Fresh targeted or full certification for the remediated 40 ms model."""
from __future__ import annotations

import argparse
import pickle
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

import certify_numbers_board_pose_40ms_multisession as core

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_FILE = REPO_ROOT / "models/mpu6050_numbers_40ms_remediated_model.pkl"
OUT = REPO_ROOT / "results/numbers/board_pose_study_40ms/multisession/remediation/certification"
OUT.mkdir(parents=True, exist_ok=True)
TARGETS = {
    "BOARD_FACE_UP": list("36"),
    "BOARD_FACE_DOWN": list("36"),
    "BOARD_FACE_VERTICAL": list("9"),
}


def args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["targeted", "full"], default="targeted")
    parser.add_argument("--trials", type=int)
    value = parser.parse_args()
    if value.trials is None:
        value.trials = 10 if value.mode == "targeted" else 5
    if value.trials < 1:
        parser.error("--trials must be >= 1")
    return value


def select_model(saved: dict, pose: str):
    if saved["strategy"] == "shared":
        return saved["model"]
    return saved["pose_models"][pose]


def confidence(model, X):
    prediction = str(model.predict(X)[0])
    probabilities = {}
    if hasattr(model, "predict_proba"):
        values = model.predict_proba(X)[0]
        probabilities = {str(k): float(v) for k, v in zip(model.classes_, values)}
    return prediction, probabilities.get(prediction, np.nan), probabilities


def raw_row(actual, trial, pose, mode, recording, elapsed):
    row = core.make_raw_row(actual, trial, pose, recording, elapsed)
    row.update({"certification_mode": mode, "dataset_role": "test_only_certification"})
    return row


def main() -> None:
    cfg = args()
    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)
    with open(MODEL_FILE, "rb") as handle:
        saved = pickle.load(handle)
    if saved.get("protocol_id") != core.PROTOCOL_ID:
        raise RuntimeError("Model protocol mismatch")

    pose = core.choose_pose()
    classes = TARGETS[pose] if cfg.mode == "targeted" else core.CLASSES
    model = select_model(saved, pose)
    feature_mode = str(saved["feature_mode"])
    print("Mode:", cfg.mode)
    print("Pose:", pose)
    print("Classes:", ", ".join(classes))
    print("Trials per class:", cfg.trials)
    print("Strategy:", saved["strategy"])
    print("Feature mode:", feature_mode)
    print("Model:", saved["model_name"])

    ser = core.open_serial(core.choose_serial_port())
    raw_rows, result_rows = [], []
    try:
        for actual in classes:
            for trial in range(1, cfg.trials + 1):
                while True:
                    print(f"Digit {actual} - Trial {trial}/{cfg.trials}")
                    if input("ENTER when ready or q: ").strip().lower() == "q":
                        raise KeyboardInterrupt
                    core.countdown()
                    try:
                        recording, elapsed = core.capture_recording(ser)
                    except Exception as exc:
                        print("CAPTURE FAILED:", exc, "Trial NOT saved.")
                        action = input("ENTER retry, r reconnect, q quit: ").strip().lower()
                        if action == "q":
                            raise KeyboardInterrupt
                        if action == "r":
                            ser = core.reconnect_serial(ser)
                        continue
                    X = core.extract_features(recording, feature_mode).reshape(1, -1)
                    prediction, conf, probabilities = confidence(model, X)
                    correct = prediction == actual
                    print("Prediction:", prediction)
                    print("Result:", "CORRECT" if correct else "WRONG")
                    if np.isfinite(conf):
                        print(f"Confidence: {conf * 100:.2f}%")
                    raw_rows.append(raw_row(actual, trial, pose, cfg.mode, recording, elapsed))
                    row = {
                        "actual": actual,
                        "trial_number": trial,
                        "orientation_id": pose,
                        "certification_mode": cfg.mode,
                        "prediction": prediction,
                        "correct": correct,
                        "confidence": conf,
                        "capture_seconds": elapsed,
                    }
                    for label in core.CLASSES:
                        row[f"prob_{label}"] = probabilities.get(label, np.nan)
                    result_rows.append(row)
                    break
    except KeyboardInterrupt:
        print("Certification stopped.")
    finally:
        try:
            ser.close()
        except Exception:
            pass

    if not result_rows:
        return
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"numbers_0_9_40ms_remediated_{cfg.mode}_{pose}_{timestamp}"
    raw_file = OUT / f"{prefix}_raw.csv"
    results_file = OUT / f"{prefix}_results.csv"
    summary_file = OUT / f"{prefix}_summary.txt"
    pd.DataFrame(raw_rows).to_csv(raw_file, index=False)
    results = pd.DataFrame(result_rows)
    results.to_csv(results_file, index=False)

    correct_total = int(results["correct"].sum())
    total = len(results)
    print("=" * 72)
    print("FINAL CERTIFICATION RESULTS")
    print("=" * 72)
    print(f"Overall: {correct_total}/{total}")
    print(f"Accuracy: {100 * correct_total / total:.2f}%")
    lines = [
        f"Mode: {cfg.mode}\nPose: {pose}\nOverall: {correct_total}/{total}\n",
        f"Accuracy: {correct_total / total:.4f}\n\n",
    ]
    passed = True
    for label in classes:
        subset = results[results["actual"] == label]
        n = int(subset["correct"].sum())
        rate = n / len(subset)
        print(f"{label}: {n}/{len(subset)} ({rate * 100:.1f}%)")
        lines.append(f"{label}: {n}/{len(subset)} ({rate * 100:.1f}%)\n")
        if cfg.mode == "targeted" and rate < 0.8:
            passed = False
    if cfg.mode == "targeted":
        print("TARGETED >=80% PER CLASS:", "PASS" if passed else "FAIL")
        lines.append(f"\nTargeted >=80% per class: {'PASS' if passed else 'FAIL'}\n")
    lines += [f"\nRaw: {raw_file}\n", f"Results: {results_file}\n"]
    summary_file.write_text("".join(lines))
    print("Saved raw:", raw_file)
    print("Saved results:", results_file)
    print("Saved summary:", summary_file)
    print("Training data and model were NOT modified.")


if __name__ == "__main__":
    main()
