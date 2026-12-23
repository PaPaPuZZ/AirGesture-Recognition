
from pathlib import Path
from datetime import datetime
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "data" / "continuous_50ms_v2"
    / "V2_NUM_CONTROLLED_01"
    / "20261221_211500"
    / "stream.csv"
)

SEGMENTATION = (
    ROOT / "results" / "continuous_50ms"
    / "segmentation_v2"
    / "20261221_232533_812132"
)

CHANNELS = [
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

WINDOW = 80
PRE_BUFFER = 5


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def validate_window(X):

    if X.shape != (80, 6):
        return False

    if not np.isfinite(X).all():
        return False

    accel = np.linalg.norm(
        X[:, :3], axis=1
    )

    if np.any(accel == 0):
        return False

    if np.all(np.ptp(X, axis=0) == 0):
        return False

    if not 7 <= np.median(accel) <= 13:
        return False

    return True


def main():

    original_hash = sha256(SOURCE)

    df = pd.read_csv(SOURCE)

    X = df[CHANNELS].to_numpy(dtype=float)

    t = (
        df["t_ms"].to_numpy()
        - df["t_ms"].iloc[0]
    ) / 1000.0

    assert np.isfinite(X).all()
    assert np.all(np.diff(df["sample"]) == 1)
    assert np.all(
        (np.diff(df["t_ms"]) >= 45)
        & (np.diff(df["t_ms"]) <= 55)
    )

    events = pd.read_csv(
        SOURCE.parent / "sensor_events.csv"
    )

    assert len(events) == 0

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    out = (
        ROOT / "results"
        / "continuous_50ms"
        / "window_optimization_v1"
        / stamp
    )

    out.mkdir(parents=True, exist_ok=False)

    summary = []

    for candidate in [
        "candidate_01",
        "candidate_02",
        "candidate_03"
    ]:

        path = (
            SEGMENTATION / candidate
            / "NUMBERS" / "segments.csv"
        )

        segment_hash = sha256(path)

        segments = pd.read_csv(path)

        segments = segments.sort_values(
            "start_index"
        ).reset_index(drop=True)

        records = []
        windows = []
        ids = []

        for i, row in segments.iterrows():

            start = int(row["start_index"])
            end = int(row["end_index"])

            previous_end = (
                int(segments.iloc[i-1]["end_index"])
                if i > 0 else -1
            )

            next_start = (
                int(segments.iloc[i+1]["start_index"])
                if i + 1 < len(segments)
                else len(X)
            )

            preferred_left = start - PRE_BUFFER

            lower = max(
                0,
                previous_end + 1,
                end - WINDOW + 1
            )

            upper = min(
                start,
                next_start - WINDOW,
                len(X) - WINDOW
            )

            status = "REJECTED"
            reason = ""
            selected_left = None
            selected_right = None
            shift = None

            if row["end_reason"] != "quiet":

                reason = "Incomplete motion boundary"

            elif lower > upper:

                reason = "Insufficient isolated samples"

            else:

                selected_left = int(
                    np.clip(
                        preferred_left,
                        lower,
                        upper
                    )
                )

                selected_right = (
                    selected_left + WINDOW
                )

                window = X[
                    selected_left:selected_right
                ]

                if not validate_window(window):

                    reason = "Sensor quality failure"

                else:

                    shift = (
                        selected_left - preferred_left
                    )

                    status = (
                        "ORIGINAL"
                        if shift == 0
                        else "SHIFTED"
                    )

                    reason = "PASS"

                    windows.append(window.copy())
                    ids.append(int(row["segment"]))

            records.append({
                "segment": int(row["segment"]),
                "gesture_start_s": t[start],
                "gesture_end_s": t[end],
                "previous_end_index": previous_end,
                "next_start_index": next_start,
                "available_isolated_samples":
                    next_start - previous_end - 1,
                "preferred_left": preferred_left,
                "feasible_left_min": lower,
                "feasible_left_max": upper,
                "selected_left": selected_left,
                "selected_right": selected_right,
                "shift_samples": shift,
                "shift_ms":
                    shift * 50
                    if shift is not None
                    else None,
                "status": status,
                "reason": reason
            })

        folder = out / candidate
        folder.mkdir()

        table = pd.DataFrame(records)

        table.to_csv(
            folder / "optimized_windows.csv",
            index=False
        )

        array = (
            np.asarray(windows)
            if windows
            else np.empty((0, 80, 6))
        )

        np.savez_compressed(
            folder / "optimized_windows.npz",
            X=array,
            segment_ids=np.asarray(ids, dtype=int)
        )

        print("\nCANDIDATE:", candidate)
        print("=" * 70)

        print(
            table[[
                "segment",
                "gesture_start_s",
                "gesture_end_s",
                "available_isolated_samples",
                "shift_ms",
                "status",
                "reason"
            ]].to_string(index=False)
        )

        original = int(
            (table["status"] == "ORIGINAL").sum()
        )

        shifted = int(
            (table["status"] == "SHIFTED").sum()
        )

        rejected = int(
            (table["status"] == "REJECTED").sum()
        )

        summary.append({
            "candidate": candidate,
            "detected": len(table),
            "original_windows": original,
            "shifted_windows": shifted,
            "total_eligible": len(windows),
            "rejected": rejected
        })

        assert sha256(path) == segment_hash

    table = pd.DataFrame(summary)

    table.to_csv(
        out / "optimization_summary.csv",
        index=False
    )

    manifest = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": original_hash,
        "segmentation": str(
            SEGMENTATION.relative_to(ROOT)
        ),
        "window_samples": WINDOW,
        "sampling_interval_ms": 50,
        "padding_used": False,
        "interpolation_used": False,
        "gesture_labels_verified": False,
        "formal_evaluation_approved": False
    }

    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    assert sha256(SOURCE) == original_hash

    print("\nWINDOW OPTIMIZATION SUMMARY")
    print("=" * 70)
    print(table.to_string(index=False))

    print("\nSOURCE DATA INTEGRITY: PASS")
    print("Saved:", out.resolve())
    print("Original datasets were NOT modified.")
    print("No trained models were modified.")
    print("WINDOW OPTIMIZATION: COMPLETE")


if __name__ == "__main__":
    main()
