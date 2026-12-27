"""macOS Terminal, AirGesture-Recognition root. SPACE starts a trial, Q ends.
Default prompted benchmark. --free for unprompted multi-digit entry.
"""
import argparse
import csv
import glob
import json
import os
from pathlib import Path
import select
import sys
import termios
import time
import tty
from datetime import datetime
import numpy as np

clock = time.monotonic
WEIGHTS = [.81, .09, .10]


def packet(raw):
    if not raw.endswith(b"\n"):
        raise ValueError("incomplete packet or timeout")
    parts = raw.strip().split(b",")
    if len(parts) != 8:
        raise ValueError("expected eight CSV fields")
    idx, ms = map(int, parts[:2])
    xyz = tuple(map(float, parts[2:]))
    if not np.isfinite(xyz).all() or not any(xyz[:3]):
        raise ValueError("invalid IMU values")
    return idx, ms, *xyz


def key(fd):
    if select.select([fd], [], [], 0)[0]:
        k = os.read(fd, 1)
        if k in (b"", b"q", b"Q"):
            raise KeyboardInterrupt
        return k == b" "
    return False


def ready(ser, fd, prompt):
    # Discard any data buffered during model inference and wait for fresh packets.
    ser.reset_input_buffer()
    termios.tcflush(fd, termios.TCIFLUSH)
    print("\nHold still while the 20 Hz stream synchronizes (Q to finish).",flush=True)
    last = None
    stable = 0
    since = clock()
    while True:
        raw = ser.readline()
        now = clock()
        try:
            p = packet(raw)
        except ValueError:
            p = None
        ok = (last is not None and p is not None and p[0]==last[0]+1
              and 45<=p[1]-last[1]<=55 and .035<=now-then<=.070)
        if not ok and stable>=20:
            print("\nStream interrupted. Resynchronizing...",flush=True)
            since = now
        stable = stable+1 if ok else 0
        last,then = p,now
        pressed = key(fd)
        if stable==20:
            print(f"READY   {prompt}   |   SPACE to draw   |   Q to finish",flush=True)
        if stable>=20:
            if pressed:
                return p,now
        elif now-since>45:
            raise RuntimeError("No stable 20 Hz stream. Check the port, firmware and wiring.")


def capture(ser, fd, last, previous, path):
    rows,errors = [],[]
    with path.open("x",newline="") as file:
        writer = csv.writer(file)
        writer.writerow("elapsed_s sample t_ms ax ay az gx gy gz error".split())
        print("DRAW NOW   4.00 seconds",flush=True)
        start = clock()
        update = start
        # Never signal STOP before four elapsed seconds. Allow the 80th packet
        # to arrive just after 4 s due to USB timing. Never pad or interpolate.
        while True:
            now = clock()
            if now-start>=4 and (len(rows)>=80 or errors or now-start>=4.15):
                break
            key(fd)  # additional spaces cannot terminate or restart a trial
            if len(rows)>=80 and not ser.in_waiting:
                time.sleep(.002)
                continue
            raw = ser.readline()
            now = clock()
            elapsed = now-start
            try:
                p = packet(raw)
            except ValueError as exc:
                errors.append(str(exc))
                writer.writerow([elapsed]+[""]*8+[str(exc)])
                continue
            err = ""
            if p[0]!=last[0]+1 or not 45<=p[1]-last[1]<=55:
                err = "sample gap or device timing error"
            elif not .010<=now-previous<=.110:
                err = "USB burst or host timing error"
            if err:
                errors.append(err)
            last,previous = p,now
            rows.append(p)
            writer.writerow([elapsed,*p,err])
            if now>=update:
                print(f"\r{max(0,4-elapsed):4.2f}s left  A " +
                      " ".join(f"{v:6.2f}" for v in p[2:5])+"  G "+
                      " ".join(f"{v:6.2f}" for v in p[5:])+"   ",end="",flush=True)
                update = now+.10
        duration = clock()-start
        print(f"\nSTOP   {duration:.3f} s   |   {len(rows)} packets",flush=True)
    if len(rows)!=80 or duration>4.20:
        errors.append("expected 80 timely samples")
    if len(rows)==80:
        x = np.asarray(rows,dtype=float)[:,2:]
        if np.all(np.ptp(x,axis=0)==0):
            errors.append("frozen readings")
        if not 3920<=rows[-1][1]-rows[0][1]<=3980:
            errors.append("unexpected device span")
    return (None if errors else x),duration,", ".join(dict.fromkeys(errors))


def session(ser,fd,model,target,out,summary):
    attempts = 0
    while target is None or len(summary["digits"])<len(target):
        i = len(summary["digits"])
        expected = None if target is None else target[i]
        prompt = f"Digit {i+1} (free entry)" if target is None else f"{i+1}/{len(target)}   Draw {expected}"
        last,when = ready(ser,fd,prompt)
        attempts += 1
        name = f"attempt_{attempts:03}.csv"
        x,elapsed,reason = capture(ser,fd,last,when,out/name)
        record = dict(attempt=attempts,position=i+1,target=expected,seconds=elapsed,file=name,error=reason)
        if reason:
            print("REJECTED —",reason,"  Retry this position when ready.")
            summary["rejected"] += 1
        else:
            t = clock()
            r = model.predict(x)
            digit = str(r["prediction"])
            record.update(prediction=digit,score=float(r["score"]),inference_s=clock()-t,
                          rf=str(r["rf_prediction"]),cnn=str(r["cnn_prediction"]),dtw=str(r["dtw_prediction"]))
            summary["digits"] += digit
            print(f"Prediction {digit}   RF {record['rf']}   CNN {record['cnn']}   DTW {record['dtw']}   score {r['score']:.3f}")
            print("Number so far   "+summary["digits"])
            if expected is not None:
                record["correct"] = digit==expected
                summary["correct"] += int(record["correct"])
                print(f"Expected {expected}   |   {summary['correct']}/{i+1} correct")
        with (out/"attempts.jsonl").open("a") as f:
            f.write(json.dumps(record)+"\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--sequence",default="5820719364")
    mode.add_argument("--free",action="store_true")
    ap.add_argument("--port")
    args = ap.parse_args()
    if not args.sequence or any(c not in "0123456789" for c in args.sequence):
        ap.error("Use digits 0 to 9 only")
    if not sys.stdin.isatty():
        ap.error("Use an interactive macOS Terminal")
    ports = sorted(glob.glob("/dev/cu.usbmodem*")+glob.glob("/dev/cu.usbserial*"))
    if not args.port and len(ports)!=1:
        ap.error("Specify --port DEVICE. Detected: "+str(ports))
    port = args.port or ports[0]
    target = None if args.free else args.sequence
    sys.path.insert(0,str(Path("scripts/inference").resolve()))
    import serial
    from recognize_continuous_numbers_50ms import validate_frozen_model
    from ensemble_50ms import GestureEnsemble
    config,protected = validate_frozen_model()
    model = GestureEnsemble(config)
    if not np.allclose(model.weights,WEIGHTS,atol=1e-8,rtol=0):
        raise RuntimeError("Unexpected frozen weights")
    out = Path("results/continuous_50ms/live_triggered_v1")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Saving to",out,flush=True)
    summary = dict(port=port,target=target,digits="",weights=WEIGHTS,correct=0 if target else None,
                   rejected=0,status="interrupted",integrity_after=False)
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        with serial.Serial(port,115200,timeout=.12) as ser:
            tty.setcbreak(fd)
            session(ser,fd,model,target,out,summary)
            summary["status"]="complete"
    except KeyboardInterrupt:
        summary["status"]="stopped"
    finally:
        termios.tcsetattr(fd,termios.TCSAFLUSH,old)
        try:
            _,after = validate_frozen_model()
            if after!=protected:
                raise RuntimeError("Protected file set changed")
            summary["integrity_after"]=True
        finally:
            n = len(summary["digits"])
            if target and n:
                summary["accuracy_pct"] = 100*summary["correct"]/n
            (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
            print("\nFINAL",summary["status"]," | Number",summary["digits"] or "(empty)")
            if target and n:
                print(f"Target {target}   {summary['correct']}/{n} correct ({summary['accuracy_pct']:.1f}% of completed trials)")
            print("Rejected attempts",summary["rejected"]," | Saved",out)


if __name__=="__main__":
    main()
