#!/usr/bin/env python3
"""Collect targeted 40 ms numeric remediation data without touching certification files."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np

import collect_characters_board_pose_40ms as core

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "data/numbers/board_pose_study_40ms/remediation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TRIALS = 10
TASK_ID = "numbers_0_9"
REMEDIATION_ID = "CERT_20261115_TARGETED_V1"
POSES = {"1": "BOARD_FACE_UP", "2": "BOARD_FACE_DOWN", "3": "BOARD_FACE_VERTICAL"}
TARGETS = {
    "BOARD_FACE_UP": list("13678"),
    "BOARD_FACE_DOWN": list("35689"),
    "BOARD_FACE_VERTICAL": list("09"),
}
REASONS = {
    "BOARD_FACE_UP": "3->1/7/8 and 6->7",
    "BOARD_FACE_DOWN": "3->5/8 and 6->3/5/9",
    "BOARD_FACE_VERTICAL": "9->0",
}


def choose_pose() -> str:
    print("Board pose:")
    for key, pose in POSES.items():
        print(f"  {key}. {pose}")
    while True:
        choice = input("Choose [1/2/3]: ").strip()
        if choice in POSES:
            return POSES[choice]
        print("Invalid selection.")


def metadata() -> dict:
    pose = choose_pose()
    participant = core.clean_identifier(input("Participant ID: "))
    default = datetime.now().strftime("%Y%m%d_%H%M%S")
    value = input(f"Session ID [ENTER for {default}]: ").strip()
    session = core.clean_identifier(value) if value else default
    hand = input("Dominant hand: ").strip().lower() or "unspecified"
    plane = core.clean_identifier(input("Writing plane: "))
    notes = input("Notes [optional]: ").strip()
    path = OUT_DIR / f"numbers_0_9_40ms_remediation_{participant}_{session}_{pose}.csv"
    return {
        "task_id": TASK_ID,
        "participant_id": participant,
        "session_id": session,
        "dominant_hand": hand,
        "orientation_id": pose,
        "board_pose": pose,
        "writing_plane": plane,
        "condition_notes": notes,
        "target_classes": TARGETS[pose],
        "output_file": path,
    }


def make_row(meta: dict, label: str, trial: int, recording: np.ndarray, elapsed: float) -> dict:
    row = core.make_row(meta, label, trial, recording, elapsed)
    row.update({
        "dataset_role": "training_remediation",
        "remediation_id": REMEDIATION_ID,
        "remediation_reason": REASONS[meta["orientation_id"]],
    })
    return row


def load_existing(meta: dict) -> pd.DataFrame:
    path = meta["output_file"]
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    for column, expected in {
        "participant_id": meta["participant_id"],
        "session_id": meta["session_id"],
        "orientation_id": meta["orientation_id"],
        "remediation_id": REMEDIATION_ID,
    }.items():
        if column not in df or set(df[column].astype(str).unique()) != {str(expected)}:
            raise RuntimeError(f"Existing file metadata mismatch: {column}")
    print(f"Resuming {path.name}: {len(df)} rows")
    return df


def count(df: pd.DataFrame, label: str) -> int:
    if df.empty:
        return 0
    return int((df["actual"].map(core.normalize_label) == label).sum())


def validate(df: pd.DataFrame, meta: dict) -> None:
    labels = df["actual"].map(core.normalize_label)
    sensor = [c for c in df if c.startswith("value_")]
    numeric = df[sensor].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(float)
    print("=" * 72)
    print("TARGETED REMEDIATION VALIDATION")
    print("=" * 72)
    print("Pose:", meta["orientation_id"], "Rows:", len(df))
    ok = len(df) == len(meta["target_classes"]) * TRIALS
    for label in meta["target_classes"]:
        n = int((labels == label).sum())
        print(f"{label}: {n}/{TRIALS}")
        ok &= n == TRIALS
    missing = int(numeric.isna().sum().sum())
    finite = bool(np.all(np.isfinite(values)))
    duplicates = int(pd.DataFrame(values).duplicated().sum())
    print("Sensor columns:", len(sensor))
    print("Missing values:", missing)
    print("All finite:", finite)
    print("Exact duplicates:", duplicates)
    ok &= len(sensor) == 600 and missing == 0 and finite and duplicates == 0
    print("TARGETED REMEDIATION:", "PASS" if ok else "CHECK REQUIRED")


def main() -> None:
    meta = metadata()
    print("Classes:", ", ".join(meta["target_classes"]))
    print("Reason:", REASONS[meta["orientation_id"]])
    existing = load_existing(meta)
    rows = existing.to_dict("records") if not existing.empty else []
    ser = core.open_serial(core.choose_serial_port())
    try:
        for label in meta["target_classes"]:
            done = count(pd.DataFrame(rows), label)
            for trial in range(done + 1, TRIALS + 1):
                while True:
                    print(f"Digit {label} - Trial {trial}/{TRIALS}")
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
                    rows.append(make_row(meta, label, trial, recording, elapsed))
                    pd.DataFrame(rows).to_csv(meta["output_file"], index=False)
                    print("SAVED. Rows:", len(rows))
                    break
    except KeyboardInterrupt:
        print("Collection stopped.")
    finally:
        try:
            ser.close()
        except Exception:
            pass
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(meta["output_file"], index=False)
        validate(df, meta)
        print("Saved:", meta["output_file"])


if __name__ == "__main__":
    main()
