
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "continuous_50ms"

CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]

SAMPLE_MS = 50
SMOOTH = 5
START_COUNT = 3
STOP_COUNT = 12
MIN_SAMPLES = 7
MAX_SAMPLES = 80
PRE_BUFFER = 5

SESSIONS = [
    "STREAM_REST_01",
    "STREAM_MOTION_01",
    "STREAM_RELIABILITY_01",
    "STREAM_SEQUENCE_01",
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
            f"{session}: expected exactly one "
            f"stream.csv, found {len(paths)}"
        )

    return paths[0]


def load_stream(path):
    df = pd.read_csv(path)

    required = [
        "sample",
        "t_ms",
        "host_seconds",
        *CHANNELS,
    ]

    if not set(required).issubset(df.columns):
        raise ValueError("Missing stream columns")

    values = df[required].to_numpy(dtype=float)

    if len(df) < 80:
        raise ValueError("Stream too short")

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite stream values")

    if not np.all(np.diff(df["sample"]) == 1):
        raise ValueError("Sample index discontinuity")

    dt = np.diff(df["t_ms"].to_numpy())

    if not np.all((dt >= 45) & (dt <= 55)):
        raise ValueError("Unexpected sampling interval")

    X = df[CHANNELS].to_numpy(dtype=float)

    if np.any(np.all(X[:, :3] == 0, axis=1)):
        raise ValueError("Zero acceleration packet")

    if np.all(np.ptp(X, axis=0) == 0):
        raise ValueError("Frozen stream")

    events = pd.read_csv(
        path.parent / "sensor_events.csv"
    )

    if len(events):
        raise ValueError("Sensor events present")

    return df


def motion_features(df, gravity_reference):
    X = df[CHANNELS].to_numpy(dtype=float)

    accel = np.linalg.norm(X[:, :3], axis=1)
    gyro = np.linalg.norm(X[:, 3:], axis=1)

    accel_dev = np.abs(
        accel - gravity_reference
    )

    a = pd.Series(accel_dev).rolling(
        SMOOTH, min_periods=1
    ).mean().to_numpy()

    g = pd.Series(gyro).rolling(
        SMOOTH, min_periods=1
    ).mean().to_numpy()

    return a, g


def calibrate(rest):
    accel = np.linalg.norm(
        rest[CHANNELS[:3]].to_numpy(), axis=1
    )

    gravity_reference = float(
        np.median(accel)
    )

    a, g = motion_features(
        rest, gravity_reference
    )

    a_on = max(
        0.20,
        float(np.percentile(a, 99))
    )

    g_on = max(
        0.20,
        float(np.percentile(g, 99))
    )

    a_off = 0.65 * a_on
    g_off = 0.65 * g_on

    return {
        "gravity_reference": gravity_reference,
        "accel_on": a_on,
        "accel_off": a_off,
        "gyro_on": g_on,
        "gyro_off": g_off,
    }


def segment_stream(df, config):
    a, g = motion_features(
        df, config["gravity_reference"]
    )

    active = (
        (a >= config["accel_on"]) |
        (g >= config["gyro_on"])
    )

    quiet = (
        (a <= config["accel_off"]) &
        (g <= config["gyro_off"])
    )

    segments = []
    start = None
    active_count = 0
    quiet_count = 0
    armed = False

    def finish(end, reason):
        nonlocal start

        duration = end - start + 1

        if duration >= MIN_SAMPLES:
            segments.append({
                "start_index": int(start),
                "end_index": int(end),
                "samples": int(duration),
                "duration_s": duration * 0.05,
                "end_reason": reason,
            })

    for i in range(len(df)):

        if start is None:

            # Require an idle period before arming.
            if not armed:
                quiet_count = (
                    quiet_count + 1
                    if quiet[i] else 0
                )

                if quiet_count >= STOP_COUNT:
                    armed = True
                    quiet_count = 0

                continue

            active_count = (
                active_count + 1
                if active[i] else 0
            )

            if active_count >= START_COUNT:
                start = max(
                    0, i - START_COUNT + 1
                )

                quiet_count = 0
                active_count = 0

            continue

        quiet_count = (
            quiet_count + 1
            if quiet[i] else 0
        )

        if quiet_count >= STOP_COUNT:

            end = i - STOP_COUNT

            finish(end, "quiet")

            start = None
            armed = True
            active_count = 0
            quiet_count = 0

        elif i - start + 1 >= MAX_SAMPLES:

            finish(i, "maximum_duration")

            start = None
            armed = False
            active_count = 0
            quiet_count = 0

    if start is not None:
        finish(len(df) - 1, "stream_end")

    return segments, a, g


def analyse(session, df, config, out):
    segments, a, g = segment_stream(
        df, config
    )

    X = df[CHANNELS].to_numpy(dtype=float)

    t = (
        df["t_ms"].to_numpy()
        - df["t_ms"].iloc[0]
    ) / 1000.0

    records = []
    windows = []
    window_ids = []

    for number, item in enumerate(
        segments, start=1
    ):
        start = item["start_index"]
        end = item["end_index"]

        left = max(0, start - PRE_BUFFER)
        right = left + 80

        next_start = (
            segments[number]["start_index"]
            if number < len(segments)
            else len(df)
        )

        # Preserve real samples instead of padding
        # or stretching the original recording.
        eligible = (
            item["end_reason"] == "quiet"
            and start >= PRE_BUFFER
            and right <= len(X)
            and end < right
            and next_start >= right
        )

        record = {
            "segment": number,
            **item,
            "start_seconds": float(t[start]),
            "end_seconds": float(t[end]),
            "window_start_index": left,
            "window_end_exclusive": right,
            "eligible_80x6": bool(eligible),
            "peak_accel_deviation": float(
                np.max(a[start:end+1])
            ),
            "peak_gyro": float(
                np.max(g[start:end+1])
            ),
        }

        records.append(record)

        if eligible:
            windows.append(X[left:right])
            window_ids.append(number)

    folder = out / session
    folder.mkdir()

    columns = [
        "segment", "start_index", "end_index",
        "samples", "duration_s", "end_reason",
        "start_seconds", "end_seconds",
        "window_start_index",
        "window_end_exclusive",
        "eligible_80x6",
        "peak_accel_deviation", "peak_gyro",
    ]

    table = pd.DataFrame(
        records, columns=columns
    )

    table.to_csv(
        folder / "segments.csv", index=False
    )

    array = (
        np.asarray(windows)
        if windows
        else np.empty((0, 80, 6))
    )

    np.savez_compressed(
        folder / "candidate_windows.npz",
        X=array,
        segment_ids=np.asarray(
            window_ids, dtype=int
        ),
    )

    pd.DataFrame({
        "seconds": t,
        "accel_activity": a,
        "gyro_activity": g,
    }).to_csv(
        folder / "motion_features.csv",
        index=False
    )

    fig, axes = plt.subplots(
        2, 1,
        figsize=(16, 6),
        sharex=True
    )

    features = [
        (
            a,
            config["accel_on"],
            config["accel_off"],
            "Acceleration deviation (m/s^2)"
        ),
        (
            g,
            config["gyro_on"],
            config["gyro_off"],
            "Angular velocity (rad/s)"
        ),
    ]

    for ax, (signal, on, off, label) in zip(
        axes, features
    ):
        ax.plot(t, signal, linewidth=0.8)

        ax.axhline(
            on, color="red",
            linestyle="--", label="Start threshold"
        )

        ax.axhline(
            off, color="orange",
            linestyle=":", label="Stop threshold"
        )

        for item in records:
            ax.axvspan(
                item["start_seconds"],
                item["end_seconds"],
                alpha=0.18,
                color="green",
            )

        ax.set_ylabel(label)
        ax.legend(loc="upper right")
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Time (seconds)")

    fig.suptitle(
        f"{session}: automatic motion segments"
    )

    fig.tight_layout()

    fig.savefig(
        folder / "segmentation.png",
        dpi=150
    )

    plt.close(fig)

    print("\nSESSION:", session)
    print("=" * 65)
    print("Input samples:", len(df))
    print("Detected segments:", len(records))
    print("Eligible 80 x 6 windows:", len(windows))

    print(
        "Maximum-duration segments:",
        sum(
            r["end_reason"] == "maximum_duration"
            for r in records
        )
    )

    if len(table):
        print(
            table[[
                "segment",
                "start_seconds",
                "end_seconds",
                "duration_s",
                "end_reason",
                "eligible_80x6",
            ]].round(3).to_string(index=False)
        )

    return {
        "session": session,
        "samples": len(df),
        "segments": len(records),
        "eligible_windows": len(windows),
        "maximum_duration_segments": sum(
            r["end_reason"] == "maximum_duration"
            for r in records
        ),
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
        session: find_stream(session)
        for session in SESSIONS
    }

    hashes = {
        session: sha256(path)
        for session, path in paths.items()
    }

    streams = {
        session: load_stream(path)
        for session, path in paths.items()
    }

    print("CONTINUOUS DATA VALIDATION: PASS")

    config = calibrate(
        streams["STREAM_REST_01"]
    )

    print("\nREST-BASED CALIBRATION")
    print("=" * 65)

    print(json.dumps(config, indent=2))

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    out = (
        ROOT / "results" / "continuous_50ms"
        / "segmentation_v1" / stamp
    )

    out.mkdir(
        parents=True, exist_ok=False
    )

    summary = []

    for session in SESSIONS:
        summary.append(
            analyse(
                session,
                streams[session],
                config,
                out
            )
        )

    table = pd.DataFrame(summary)

    table.to_csv(
        out / "segmentation_summary.csv",
        index=False
    )

    manifest = {
        "config": config,
        "sample_interval_ms": SAMPLE_MS,
        "smoothing_samples": SMOOTH,
        "start_count": START_COUNT,
        "stop_count": STOP_COUNT,
        "minimum_samples": MIN_SAMPLES,
        "maximum_samples": MAX_SAMPLES,
        "pre_buffer_samples": PRE_BUFFER,
        "source_hashes": hashes,
        "source_files": {
            k: str(v.relative_to(ROOT))
            for k, v in paths.items()
        },
    }

    (out / "segmentation_config.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("\nFINAL SEGMENTATION SUMMARY")
    print("=" * 65)
    print(table.to_string(index=False))

    for session, path in paths.items():
        if sha256(path) != hashes[session]:
            raise RuntimeError("Source file changed")

    print("\nSOURCE DATA INTEGRITY: PASS")
    print("Saved:", out)
    print("Original datasets were NOT modified.")
    print("No trained models were loaded or modified.")
    print("OFFLINE SEGMENTATION: COMPLETE")


if __name__ == "__main__":
    main()
