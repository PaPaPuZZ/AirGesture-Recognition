from pathlib import Path
from datetime import datetime
import argparse
import csv
import glob
import time

import numpy as np
import pandas as pd
import serial

ROOT = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=60)
parser.add_argument("--session", required=True)
args = parser.parse_args()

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

OUT = ROOT / "data" / "continuous_50ms" / args.session / stamp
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

with serial.Serial(port, 115200, timeout=0.5) as ser:

    time.sleep(2)
    ser.reset_input_buffer()

    print("\nRecording now...")
    started = time.monotonic()
    last_report = started

    try:
        while time.monotonic() - started < args.seconds:

            raw = ser.readline()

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

passed = (
    len(df) > 0
    and not frozen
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

print("Saved:", OUT)
print("Original models and datasets were NOT modified.")
