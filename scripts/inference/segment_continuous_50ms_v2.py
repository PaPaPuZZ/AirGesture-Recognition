
from pathlib import Path
from datetime import datetime
from itertools import product
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

import segment_continuous_50ms as seg

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "continuous_50ms_v2"

SESSIONS = {
    "STATIC": "V2_REST_STATIC_01",
    "HELD": "V2_REST_HELD_01",
    "NUMBERS": "V2_NUM_CONTROLLED_01"
}

EXPECTED_CHARACTERS = 10

THRESHOLDS = [
    (0.15, 0.10),
    (0.20, 0.15),
    (0.25, 0.20),
    (0.30, 0.25),
    (0.40, 0.30),
    (0.50, 0.40)
]

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def find_stream(session):
    paths = sorted(
        (DATA / session).glob("*/stream.csv")
    )

    if len(paths) != 1:
        raise RuntimeError(
            f"{session}: expected one stream, "
            f"found {len(paths)}"
        )

    return paths[0]


def gravity_reference(df):
    X = df[
        ["ax", "ay", "az"]
    ].to_numpy(dtype=float)

    return float(
        np.median(
            np.linalg.norm(X, axis=1)
        )
    )


def validate_timing(df):

    host = df["host_seconds"].to_numpy(
        dtype=float
    )

    device = df["t_ms"].to_numpy(
        dtype=float
    ) / 1000.0

    host_duration = host[-1] - host[0]

    device_duration = (
        device[-1] - device[0]
    )

    rapid = int(
        np.sum(np.diff(host) < 0.010)
    )

    if host_duration <= 0:
        raise ValueError(
            "Invalid host duration"
        )

    host_hz = (
        len(df) - 1
    ) / host_duration

    difference = abs(
        device_duration - host_duration
    )

    if (
        rapid != 0
        or not 19 <= host_hz <= 21
        or difference > 0.5
    ):
        raise ValueError(
            "Device/host timing validation failed"
        )

    print(
        f"Host frequency={host_hz:.3f} Hz | "
        f"Timeline difference={difference:.4f}s"
    )


def configure(smooth, start_count, stop_count):

    seg.SMOOTH = int(smooth)
    seg.START_COUNT = int(start_count)
    seg.STOP_COUNT = int(stop_count)

    seg.MIN_SAMPLES = 7
    seg.MAX_SAMPLES = 80
    seg.PRE_BUFFER = 5


def config_for(gravity, accel_on, gyro_on):

    return {
        "gravity_reference": float(gravity),
        "accel_on": float(accel_on),
        "accel_off": float(accel_on * 0.65),
        "gyro_on": float(gyro_on),
        "gyro_off": float(gyro_on * 0.65)
    }


def evaluate(df, config):

    segments, _, _ = seg.segment_stream(
        df, config
    )

    eligible = 0
    maximum = 0

    for i, item in enumerate(segments):

        start = item["start_index"]
        end = item["end_index"]

        left = start - seg.PRE_BUFFER
        right = left + 80

        next_start = (
            segments[i + 1]["start_index"]
            if i + 1 < len(segments)
            else len(df)
        )

        if item["end_reason"] == "maximum_duration":
            maximum += 1

        if (
            item["end_reason"] == "quiet"
            and left >= 0
            and right <= len(df)
            and end < right
            and next_start >= right
            and (
                i == 0
                or segments[i - 1]["end_index"] < left
            )
        ):
            eligible += 1

    return {
        "detected": len(segments),
        "eligible": eligible,
        "maximum": maximum
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["offline"],
        default="offline"
    )

    args = parser.parse_args()

    paths = {
        key: find_stream(session)
        for key, session in SESSIONS.items()
    }

    hashes = {
        key: sha256(path)
        for key, path in paths.items()
    }

    streams = {}

    print("\nV2 DATASET VALIDATION")
    print("=" * 65)

    for key, path in paths.items():

        df = seg.load_stream(path)

        print(
            f"{key}: samples={len(df)}"
        )

        validate_timing(df)

        streams[key] = df

    print("DATA VALIDATION: PASS")

    static_g = gravity_reference(
        streams["STATIC"]
    )

    held_g = gravity_reference(
        streams["HELD"]
    )

    gravity = {
        "STATIC": static_g,
        "HELD": held_g,
        "NUMBERS": held_g
    }

    print("\nGRAVITY REFERENCES")

    print("Static:", round(static_g, 4))
    print("Held:", round(held_g, 4))

    records = []

    for thresholds, smooth, start, stop in product(
        THRESHOLDS,
        [3, 5, 7],
        [3, 5],
        [6, 9, 12]
    ):

        accel_on, gyro_on = thresholds

        configure(smooth, start, stop)

        metrics = {}

        for key, df in streams.items():

            config = config_for(
                gravity[key],
                accel_on,
                gyro_on
            )

            metrics[key] = evaluate(
                df, config
            )

        static = metrics["STATIC"]
        held = metrics["HELD"]
        numbers = metrics["NUMBERS"]

        count_error = abs(
            numbers["detected"]
            - EXPECTED_CHARACTERS
        )

        # Exploratory ranking only.
        # Segment counts are not detection accuracy.

        penalty = (
            5 * static["detected"]
            + 3 * held["detected"]
            + 3 * count_error
            + 2 * numbers["maximum"]
            + 2 * abs(
                numbers["eligible"]
                - EXPECTED_CHARACTERS
            )
        )

        records.append({
            "accel_on": accel_on,
            "gyro_on": gyro_on,
            "smooth": smooth,
            "start_count": start,
            "stop_count": stop,
            "static_detected": static["detected"],
            "held_detected": held["detected"],
            "numbers_detected": numbers["detected"],
            "numbers_eligible": numbers["eligible"],
            "numbers_maximum": numbers["maximum"],
            "count_error": count_error,
            "penalty": penalty
        })

    table = pd.DataFrame(records)

    table = table.sort_values(
        [
            "penalty",
            "count_error",
            "held_detected",
            "numbers_maximum",
            "numbers_eligible"
        ],
        ascending=[
            True, True, True, True, False
        ]
    ).reset_index(drop=True)

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    out = (
        ROOT
        / "results"
        / "continuous_50ms"
        / "segmentation_v2"
        / stamp
    )

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    table.to_csv(
        out / "parameter_sweep.csv",
        index=False
    )

    print("\nPARAMETER SWEEP RESULTS")
    print("=" * 65)

    print(
        "Configurations evaluated:",
        len(table)
    )

    print(
        table.head(15).to_string(
            index=False
        )
    )

    print("\nEXACT SEGMENT COUNT CONFIGURATIONS")

    exact = table[
        table["numbers_detected"]
        == EXPECTED_CHARACTERS
    ]

    print(
        exact.head(15).to_string(
            index=False
        )
    )

    summary = []

    for rank, row in table.head(3).iterrows():

        rank_dir = out / (
            f"candidate_{rank + 1:02d}"
        )

        rank_dir.mkdir()

        configure(
            row["smooth"],
            row["start_count"],
            row["stop_count"]
        )

        settings = {
            k: float(v)
            for k, v in row.items()
        }

        settings["gravity"] = gravity
        settings["exploratory_only"] = True

        (
            rank_dir / "configuration.json"
        ).write_text(
            json.dumps(settings, indent=2)
        )

        print(
            f"\nCANDIDATE {rank + 1}"
        )

        for key, df in streams.items():

            config = config_for(
                gravity[key],
                row["accel_on"],
                row["gyro_on"]
            )

            result = seg.analyse(
                key,
                df,
                config,
                rank_dir
            )

            # analyse() uses V1 window eligibility.
            # Recheck overlap with preceding motion.

            folder = rank_dir / key

            segments = pd.read_csv(
                folder / "segments.csv"
            )

            with np.load(
                folder / "candidate_windows.npz",
                allow_pickle=False
            ) as saved:

                X = saved["X"]
                ids = saved["segment_ids"]

            keep = []

            for sid in ids:

                j = int(sid) - 1

                left = int(
                    segments.iloc[j][
                        "window_start_index"
                    ]
                )

                keep.append(
                    j == 0
                    or int(
                        segments.iloc[j - 1][
                            "end_index"
                        ]
                    ) < left
                )

            keep = np.asarray(
                keep, dtype=bool
            )

            np.savez_compressed(
                folder / "strict_windows.npz",
                X=X[keep],
                segment_ids=ids[keep]
            )

            result["strict_eligible_windows"] = int(
                keep.sum()
            )

            print(
                "Strict eligible windows:",
                int(keep.sum())
            )

            summary.append({
                "candidate": rank + 1,
                **result
            })

    pd.DataFrame(summary).to_csv(
        out / "candidate_summary.csv",
        index=False
    )

    manifest = {
        "source_files": {
            k: str(v.relative_to(ROOT))
            for k, v in paths.items()
        },
        "source_hashes": hashes,
        "gravity_references": gravity,
        "configurations_tested": len(table),
        "expected_characters": EXPECTED_CHARACTERS,
        "gesture_boundaries_verified": False,
        "formal_evaluation_approved": False
    }

    (
        out / "experiment_manifest.json"
    ).write_text(
        json.dumps(manifest, indent=2)
    )

    for key, path in paths.items():

        if sha256(path) != hashes[key]:
            raise RuntimeError(
                "Source dataset changed"
            )

    print("\nSOURCE DATA INTEGRITY: PASS")

    print("Saved:", out.resolve())

    print(
        "Original datasets and trained models "
        "were NOT modified."
    )

    print(
        "AUTOMATIC SEGMENTATION V2: COMPLETE"
    )


if __name__ == "__main__":
    main()
