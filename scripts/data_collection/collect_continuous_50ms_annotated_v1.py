from pathlib import Path
from datetime import datetime
import argparse
import csv
import glob
import time
import sys
import select
import termios
import tty
from contextlib import contextmanager
import json

@contextmanager
def annotation_keyboard():
    if not sys.stdin.isatty():
        raise RuntimeError("Run interactively in macOS Terminal")
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


import numpy as np
import pandas as pd
import serial


def synchronize_stream(ser):
    print("\nSERIAL SYNCHRONIZATION")
    print("=" * 65)
    print("Discarding startup packets.")
    print("Keep the pencil stationary.")

    sync_start = time.monotonic()
    previous_host = None
    previous_device = None
    previous_index = None

    consecutive = 0
    discarded = 0
    rapid_packets = 0

    while time.monotonic() - sync_start < 120:

        raw = ser.readline()
        now = time.monotonic()

        if not raw:
            consecutive = 0
            previous_host = None
            previous_device = None
            previous_index = None
            continue

        line = raw.decode(
            "utf-8", errors="replace"
        ).strip()

        parts = line.split(",")

        try:
            if len(parts) != 8:
                raise ValueError("Invalid packet")

            index = int(parts[0])
            device = int(parts[1])

            values = np.asarray(
                parts[2:], dtype=float
            )

            if not np.isfinite(values).all():
                raise ValueError("Nonfinite packet")

            if np.linalg.norm(values[:3]) == 0:
                raise ValueError("Zero acceleration")

        except ValueError:
            consecutive = 0
            previous_host = None
            previous_device = None
            previous_index = None
            continue

        discarded += 1

        if previous_host is not None:

            host_dt = (
                now - previous_host
            ) * 1000

            device_dt = device - previous_device

            index_dt = index - previous_index

            if host_dt < 10:
                rapid_packets += 1

            stable = (
                35 <= host_dt <= 70
                and 45 <= device_dt <= 55
                and index_dt == 1
            )

            consecutive = (
                consecutive + 1 if stable else 0
            )

        previous_host = now
        previous_device = device
        previous_index = index

        if consecutive >= 20:

            print(
                "Startup packets excluded:",
                discarded
            )

            print(
                "Rapid startup packets:",
                rapid_packets
            )

            print(
                "Stable consecutive intervals:",
                consecutive
            )

            print("SERIAL SYNCHRONIZATION: PASS")

            return

    raise RuntimeError(
        "Unable to establish stable 20 Hz streaming."
    )


ROOT = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=60)
parser.add_argument("--session", required=True)
parser.add_argument("--sequence", default="0123456789")
args = parser.parse_args()
if not args.sequence or any(c not in "0123456789" for c in args.sequence):
    parser.error("Sequence must contain digits only")
markers = []
position = 0
active_start = None


if args.seconds <= 0:
    raise ValueError("Duration must be positive.")

if not args.session.replace("_", "").isalnum():
    raise ValueError("Invalid session name.")

ports = sorted(set(
    glob.glob("/dev/cu.usbmodem*") +
    glob.glob("/dev/cu.usbserial*")
))

if not ports:
    raise RuntimeError("No Arduino serial port found.")

for i, port in enumerate(ports):
    print(f"{i + 1}: {port}")

if len(ports) == 1:
    port = ports[0]
else:
    port = ports[int(input("Choose port: ")) - 1]

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

OUT = ROOT / "data" / "continuous_50ms_annotated_v1" / args.session / stamp
OUT.mkdir(parents=True, exist_ok=False)

rows = []
errors = []
previous_index = None
previous_time = None
missing = 0
resets = 0
intervals = []
zero_samples = 0

print("\nCONTINUOUS MPU6050 COLLECTION")
print("=" * 65)
print("Session:", args.session)
print("Port:", port)
print("Duration:", args.seconds, "seconds")
print("Sampling frequency: 20 Hz")

with serial.Serial(port, 115200, timeout=0.5) as ser, annotation_keyboard() as keyfd:

    time.sleep(2)
    ser.reset_input_buffer()


    synchronize_stream(ser)

    print("\nSTREAM READY")
    print("Begin the experiment when recording starts.")
    print("\nRecording now...")
    started = time.monotonic()
    last_report = started
    termios.tcflush(keyfd, termios.TCIFLUSH)
    print("Target:", args.sequence, flush=True)
    print("Digit:", args.sequence[0], "| SPACE to start, SPACE to end", flush=True)

    try:
        while time.monotonic() - started < args.seconds:

            raw = ser.readline()
            if select.select([keyfd], [], [], 0)[0]:
                key = __import__("os").read(keyfd, 1)
                marker_time = time.monotonic() - started
                if key == b" " and position < len(args.sequence):
                    if active_start is None:
                        active_start = marker_time
                        print(f"START {args.sequence[position]} at {marker_time:.3f}s", flush=True)
                    else:
                        markers.append([position + 1, args.sequence[position], active_start, marker_time])
                        print(f"END {args.sequence[position]} at {marker_time:.3f}s", flush=True)
                        position += 1
                        active_start = None
                        if position < len(args.sequence):
                            print("Next digit:", args.sequence[position], "| rest before starting", flush=True)
                        else:
                            print("Sequence complete. Remain still until recording ends.", flush=True)

            if not raw:
                continue

            line = raw.decode(
                "utf-8", errors="replace"
            ).strip()

            if not line:
                continue

            if line.startswith("MPU6050_STREAM_READY"):
                previous_index = None
                previous_time = None
                resets += 1
                errors.append([
                    time.monotonic() - started, line
                ])
                continue

            if line.startswith("sample,"):
                continue

            parts = line.split(",")

            if len(parts) != 8:
                errors.append([
                    time.monotonic() - started, line
                ])
                continue

            try:
                index = int(parts[0])
                timestamp = int(parts[1])
                values = np.asarray(
                    parts[2:], dtype=float
                )
            except ValueError:
                errors.append([
                    time.monotonic() - started, line
                ])
                continue

            if not np.isfinite(values).all():
                errors.append([
                    time.monotonic() - started,
                    "NONFINITE," + line
                ])
                continue

            if previous_index is not None:
                difference = index - previous_index

                if difference > 1:
                    missing += difference - 1

                elif difference <= 0:
                    resets += 1
                    errors.append([
                        time.monotonic() - started,
                        "INDEX_RESET," + line
                    ])

                elif previous_time is not None:
                    dt = timestamp - previous_time

                    if dt > 0:
                        intervals.append(dt)

            previous_index = index
            previous_time = timestamp

            accel_mag = np.linalg.norm(values[:3])
            gyro_mag = np.linalg.norm(values[3:])

            if accel_mag == 0:
                zero_samples += 1

                errors.append([
                    time.monotonic() - started,
                    "ZERO_ACCEL," + line
                ])

                continue

            rows.append([
                index,
                timestamp,
                time.monotonic() - started,
                *values,
                accel_mag,
                gyro_mag
            ])

            if time.monotonic() - last_report >= 5:

                print(
                    f"Valid={len(rows)} | "
                    f"Errors/events={len(errors)} | "
                    f"Missing={missing} | "
                    f"A={accel_mag:.3f} | "
                    f"G={gyro_mag:.3f}"
                )

                last_report = time.monotonic()

    except KeyboardInterrupt:
        print("\nCollection stopped by user.")

    elapsed = time.monotonic() - started

columns = [
    "sample",
    "t_ms",
    "host_seconds",
    "ax", "ay", "az",
    "gx", "gy", "gz",
    "accel_mag",
    "gyro_mag"
]

df = pd.DataFrame(rows, columns=columns)

df.to_csv(OUT / "stream.csv", index=False)

with (OUT / "sensor_events.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["host_seconds", "event"])
    writer.writerows(errors)

print("\nCONTINUOUS STREAM VALIDATION")
print("=" * 65)

print("Session:", args.session)
print("Duration:", round(elapsed, 3))
print("Expected samples (approx):", round(elapsed * 20))
print("Valid samples:", len(df))
print("Missing sample indices:", missing)
print("Zero acceleration packets:", zero_samples)
print("Sensor events:", len(errors))
print("Detected resets:", resets)

if len(df):
    print(
        "Effective sampling frequency:",
        round(len(df) / elapsed, 3),
        "Hz"
    )

    print(
        "Median acceleration:",
        round(df["accel_mag"].median(), 4)
    )

    print(
        "Median angular velocity:",
        round(df["gyro_mag"].median(), 4)
    )

    print(
        "Acceleration percentiles:",
        np.round(
            np.percentile(
                df["accel_mag"], [5, 50, 95, 99]
            ), 4
        )
    )

    print(
        "Gyroscope percentiles:",
        np.round(
            np.percentile(
                df["gyro_mag"], [5, 50, 95, 99]
            ), 4
        )
    )

    sensor_cols = ["ax", "ay", "az", "gx", "gy", "gz"]

    frozen = bool(
        len(df) > 1 and
        np.all(np.ptp(
            df[sensor_cols].to_numpy(), axis=0
        ) == 0)
    )

    print("Completely frozen stream:", frozen)

else:
    frozen = True

if intervals:
    print(
        "Median sample interval:",
        np.median(intervals), "ms"
    )

    print(
        "95th percentile interval:",
        np.percentile(intervals, 95), "ms"
    )

    print(
        "Maximum adjacent sample interval:",
        max(intervals), "ms"
    )


device_duration = float("nan")
host_duration = float("nan")
timeline_difference = float("inf")
device_frequency = float("nan")
host_frequency = float("nan")
rapid_intervals = 0
timing_pass = False

if len(df) > 1:

    device_times = (
        df["t_ms"].to_numpy(dtype=float)
    ) / 1000.0

    host_times = df[
        "host_seconds"
    ].to_numpy(dtype=float)

    device_duration = (
        device_times[-1] - device_times[0]
    )

    host_duration = (
        host_times[-1] - host_times[0]
    )

    device_dt = np.diff(device_times)
    host_dt = np.diff(host_times)

    index_dt = np.diff(
        df["sample"].to_numpy()
    )

    timeline_difference = abs(
        device_duration - host_duration
    )

    if device_duration > 0:
        device_frequency = (
            (len(df) - 1) / device_duration
        )

    if host_duration > 0:
        host_frequency = (
            (len(df) - 1) / host_duration
        )

    rapid_intervals = int(
        np.sum(host_dt < 0.010)
    )

    timing_pass = bool(
        np.all(index_dt == 1)
        and np.all(
            (device_dt >= 0.045)
            & (device_dt <= 0.055)
        )
        and np.all(host_dt >= 0)
        and 19 <= device_frequency <= 21
        and 19 <= host_frequency <= 21
        and timeline_difference <= max(
            0.5, args.seconds * 0.01
        )
        and rapid_intervals <= 2
        and abs(
            device_duration - args.seconds
        ) <= max(
            0.5, args.seconds * 0.01
        )
    )

print("\nENHANCED TIMING VALIDATION")
print("=" * 65)

print(
    "Device duration:",
    round(device_duration, 4)
)

print(
    "Host duration:",
    round(host_duration, 4)
)

print(
    "Device frequency:",
    round(device_frequency, 4)
)

print(
    "Host frequency:",
    round(host_frequency, 4)
)

print(
    "Timeline difference:",
    round(timeline_difference, 4)
)

print(
    "Rapid host intervals:",
    rapid_intervals
)

print(
    "Device/host timing:",
    "PASS" if timing_pass else "CHECK REQUIRED"
)


passed = (
    len(df) > 0
    and not frozen
    and timing_pass
    and 19 <= len(df) / elapsed <= 21
    and zero_samples == 0
    and missing == 0
    and len(errors) == 0
    and resets == 0
    and len(intervals) > 0
    and 48 <= np.median(intervals) <= 52
)

print(
    "\nSTREAM VALIDATION:",
    "PASS" if passed else "CHECK REQUIRED"
)

annotation_table = pd.DataFrame(markers, columns=["gesture_id", "label", "start_host_seconds", "end_host_seconds"])
annotation_table.to_csv(OUT / "annotations.csv", index=False)
covered = bool(len(df) and all(
    df["host_seconds"].iloc[0] <= m[2] < m[3] <= df["host_seconds"].iloc[-1]
    for m in markers
))
annotation_pass = bool(passed and position == len(args.sequence) and active_start is None and covered and elapsed >= args.seconds)
summary = {
    "target": args.sequence,
    "completed_annotations": len(markers),
    "stream_validation_pass": bool(passed),
    "annotation_validation_pass": annotation_pass,
    "marker_method": "manual_spacebar_host_monotonic_poll_after_serial_read",
    "unfinished_start_host_seconds": active_start,
    "formal_evaluation_approved": False,
}
(OUT / "annotation_summary.json").write_text(json.dumps(summary, indent=2))
print("ANNOTATIONS:", len(markers), "/", len(args.sequence))
print(annotation_table.to_string(index=False))
print("ANNOTATION VALIDATION:", "PASS" if annotation_pass else "CHECK REQUIRED")
print("Saved:", OUT)
print("Original models and datasets were NOT modified.")
