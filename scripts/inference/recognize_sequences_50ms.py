"""Manually segmented sequence prototype. No training or model modifications."""
import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def self_test():
    b = ''
    for c in '007':
        b += c
    assert b == '007'
    b += '7'
    assert b == '0077'
    assert b[:-1] == '007'
    assert edit_distance('HELLO', 'HELO') == 1
    assert edit_distance('2026', '2026') == 0
    print('SEQUENCE BUFFER AND METRIC SMOKE TEST: PASS')


def edit_distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(row[j]+1, nxt[-1]+1, row[j-1]+(x != y)))
        row = nxt
    return row[-1]


def load_engine(task, inference):
    base = ROOT / 'results' / task / 'board_pose_study_50ms_4s/frozen_ensemble_v1'
    manifest = json.loads((base/'manifest.json').read_text())
    config = ROOT / manifest['source_config']
    checks = {config: manifest['source_config_hash'],
              ROOT/'scripts/inference/ensemble_50ms.py': manifest['inference_code_hash']}
    checks.update({ROOT / name: value for name, value in manifest['model_hashes'].items()})
    for path, expected in checks.items():
        if inference.sha256(path) != expected:
            raise RuntimeError(f'Frozen hash mismatch: {path}')
    print(f'{task.upper()} FROZEN MODEL VALIDATION: PASS')
    return inference.GestureEnsemble(config)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=['numbers', 'letters'], default='numbers')
    p.add_argument('--mode', choices=['self-test', 'replay', 'live'], default='live')
    p.add_argument('--target', help='Optional expected sequence; used for scoring only')
    args = p.parse_args()
    if args.mode == 'self-test':
        self_test()
        return
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(ROOT/'scripts/inference'))
    import ensemble_50ms as inf
    engine = load_engine(args.task, inf)
    allowed = '0123456789' if args.task == 'numbers' else 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    target = args.target.upper() if args.target is not None else None
    if target is not None and (not target or any(c not in allowed + (' ' if args.task == 'letters' else '') for c in target)):
        p.error('Target contains invalid characters or is empty')
    cols = list(inf.SENSOR_COLS)
    if len(cols) != 480:
        raise RuntimeError('Unexpected sensor column count')
    if args.mode == 'replay':
        if args.task != 'numbers':
            p.error('Replay smoke test uses the existing numerical diagnostic session')
        path = ROOT/'data/numbers/board_pose_study_50ms_4s/numbers_0_9_50ms_PaPaPuZZ_NUM50_SENSOR_DIAGNOSTIC_01_BOARD_FACE_VERTICAL.csv'
        df = pd.read_csv(path, dtype={'actual': str})
        if len(df) != 50 or df['actual'].value_counts().to_dict() != {c:5 for c in allowed}:
            raise RuntimeError('Unexpected diagnostic class counts')
        x = df[cols].to_numpy(float).reshape(-1,80,6)
        if not np.isfinite(x).all() or (np.linalg.norm(x[:,:,:3],axis=2)==0).any() or df.duplicated(cols).any():
            raise RuntimeError('Diagnostic data quality failure')
        pred = [str(engine.predict(r)['prediction']) for r in x]
        correct = sum(a==b for a,b in zip(df['actual'],pred))
        print(f'DIAGNOSTIC REPLAY: {correct}/50 ({correct*2:.2f}%)')
        if correct != 44:
            raise RuntimeError('Expected 44/50; investigate before live use')
        print('BASELINE REPRODUCTION: PASS')
        return
    sys.path.insert(0, str(ROOT/'scripts/data_collection'))
    import collect_characters_board_pose_50ms_guarded as collector
    if (collector.NUM_SAMPLES,collector.NUM_CHANNELS)!=(80,6):
        raise RuntimeError('Collector shape mismatch')
    expected_cols = [f'value_{t}_{c}' for t in range(80) for c in range(6)]
    if cols != expected_cols:
        raise RuntimeError('Sensor ordering differs from guarded collector')
    out = ROOT/'results/sequences/50ms_manual_v1'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    buffer = ''
    first = ''
    pending_first = None
    attempts = []
    previous = []
    retries = corrections = failures = 0
    finished = False
    ser = None
    start = time.monotonic()
    fields = ['attempt','position','prediction','rf_prediction','cnn_prediction','dtw_prediction','score','margin','capture_seconds','inference_ms','decision','accepted_character']
    try:
        with (out/'attempts.csv').open('w',newline='') as log, (out/'raw.csv').open('w',newline='') as raw:
            writer = csv.DictWriter(log,fieldnames=fields)
            writer.writeheader()
            raw_writer = csv.writer(raw)
            raw_writer.writerow(['attempt']+cols)
            ser = collector.open_serial(collector.choose_serial_port())
            print('MANUAL SEQUENCE RECOGNITION READY')
            print('Enter=capture, b=backspace, s=space (letters), r=reconnect, f=finish, q=abort')
            while True:
                print(f'\nCurrent sequence: {buffer or "_"}')
                cmd = input('Command: ').strip().lower()
                if cmd == 'q': break
                if cmd == 'f':
                    if not buffer or pending_first is not None:
                        print('Complete the pending character before finishing.')
                        continue
                    finished = True
                    break
                if cmd == 'b':
                    if pending_first is not None:
                        print('Resolve pending retry before editing.')
                    elif buffer:
                        buffer = buffer[:-1]
                        corrections += 1
                    continue
                if cmd == 's' and args.task == 'letters' and pending_first is None:
                    buffer += ' '
                    first += ' '
                    continue
                if cmd == 'r':
                    ser = collector.reconnect_serial(ser)
                    continue
                if cmd: continue
                try:
                    collector.countdown()
                    recording, elapsed = collector.capture_recording(ser)
                    collector.validate_live_recording(recording, previous)
                    recording = np.asarray(recording, dtype=float)
                except Exception as e:
                    failures += 1
                    print(f'CAPTURE REJECTED: {e}\nRetry, reconnect, or quit.')
                    continue
                t = time.perf_counter()
                result = engine.predict(recording)
                ms = (time.perf_counter()-t)*1000
                pred = str(result['prediction'])
                if pred not in allowed: raise RuntimeError(f'Unexpected prediction: {pred}')
                score, margin = float(result['score']),float(result['margin'])
                if not (math.isfinite(score) and math.isfinite(margin)): raise RuntimeError('Nonfinite prediction score')
                if pending_first is None: pending_first = pred
                previous.append(dict(zip(cols, recording.reshape(-1))))
                attempt = len(attempts)+1
                raw_writer.writerow([attempt]+recording.reshape(-1).tolist()); raw.flush()
                print(f'Prediction: {pred} | score={score:.4f} | margin={margin:.4f} | inference={ms:.1f} ms')
                print('RF:',result.get('rf_prediction'),'CNN:',result.get('cnn_prediction'),'DTW:',result.get('dtw_prediction'))
                if score < .40 or margin < .15: print('UNCERTAIN — inspect before accepting (provisional thresholds)')
                while True:
                    choice = input('Enter=accept, r=retry, c=correct, q=abort: ').strip().lower()
                    if choice in ('','r','c','q'): break
                accepted = ''
                if choice == '': accepted = pred
                elif choice == 'c':
                    while True:
                        accepted = input('Correct character: ').strip().upper()
                        if len(accepted)==1 and accepted in allowed: break
                    corrections += 1
                elif choice == 'r': retries += 1
                row = {k:result.get(k,'') for k in fields}
                row.update(attempt=attempt,position=len(buffer)+1,prediction=pred,score=score,margin=margin,capture_seconds=elapsed,inference_ms=ms,decision={'':'accept','r':'retry','c':'correct','q':'abort'}[choice],accepted_character=accepted)
                attempts.append(row); writer.writerow(row); log.flush()
                if choice == 'q': break
                if accepted:
                    first += pending_first
                    pending_first = None
                    buffer += accepted
    except KeyboardInterrupt:
        print('\nInterrupted; partial logs retained.')
    finally:
        if ser is not None:
            ser.close()
        summary = {'task':args.task,'finished':finished,'target':target,'first_prediction_stream':first,'unresolved_first_prediction':pending_first,'final_output':buffer,'valid_attempts_logged':len(attempts),'capture_failures':failures,'retries':retries,'corrections_and_backspaces':corrections,'wall_seconds':time.monotonic()-start}
        if finished and target is not None:
            summary.update(first_stream_exact=first==target,final_exact=buffer==target,first_stream_CER=edit_distance(first,target)/len(target),final_CER=edit_distance(buffer,target)/len(target))
        (out/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary,indent=2)); print('Saved:',out)


if __name__ == '__main__':
    main()
