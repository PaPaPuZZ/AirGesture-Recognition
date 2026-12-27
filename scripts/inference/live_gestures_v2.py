"""Run from AirGesture-Recognition root. Vertical, 20 Hz, SPACE per character, Q stops."""
import argparse
from datetime import datetime
import glob
import hashlib
import json
from pathlib import Path
import string
import sys
import termios
import time
import tty

ROOT = Path.cwd()
MANIFEST = ROOT / 'results/letters/board_pose_study_50ms_4s/frozen_ensemble_v1/manifest.json'
ALPHABET = string.ascii_uppercase
CONFIG_HASH = '5f8cd4d3285a46120a971c5fd3c91376c37458ce671e391638e0bd8845b43115'
ENGINE_HASH = '03ff415d8451e82909fdfcf512100f681f0a57f16cdf532f09db421171e9df25'
MODEL_HASHES = {
    "results/letters/board_pose_study_50ms_4s/vertical_hybrid/grouped_fusion_20261216_011932/random_forest.pkl": "350c4d9b04453ad773e90df3e6f1115a37806142a697808b60dd9fcda0740856",
    "results/letters/board_pose_study_50ms_4s/vertical_cnn/epochs_60_seed_42/vertical_cnn.keras": "e4ef40a260688f66e281bd5ab94047ec7b9019ffcba1804ee1e944a79baab639",
    "results/letters/board_pose_study_50ms_4s/vertical_dtw/experiment_20261216_142454/dtw_model.npz": "bca25fd5cce730726b110512a6946c2d098876c347ac7be3ed5a97528f368461"
}
WEIGHTS = [.675, .075, .25]


def verify():
    manifest = json.loads(MANIFEST.read_text())
    if (manifest['task'] != 'letters' or manifest['classes'] != list(ALPHABET)
            or manifest['weights'] != WEIGHTS or manifest['model_hashes'] != MODEL_HASHES
            or manifest['source_config_hash'] != CONFIG_HASH
            or manifest['inference_code_hash'] != ENGINE_HASH):
        raise ValueError('Unexpected A-Z manifest. Check the branch and model version.')
    config = ROOT / manifest['source_config']
    checks = {config: CONFIG_HASH, ROOT/'scripts/inference/ensemble_50ms.py': ENGINE_HASH}
    checks.update({ROOT / p: h for p, h in MODEL_HASHES.items()})
    for path, expected in checks.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'File differs from frozen version: {path}')
    cfg = json.loads(config.read_text())
    if (cfg['classes'] != list(ALPHABET) or
            [cfg[k+'_weight'] for k in ('RF','CNN','DTW')] != WEIGHTS or
            {cfg[k+'_model'] for k in ('RF','CNN','DTW')} != set(MODEL_HASHES)):
        raise ValueError('Unexpected model configuration')
    print('Frozen vertical A-Z files verified. RF / CNN / DTW', WEIGHTS)
    return config


import csv
from collections import Counter
import numpy as np

sys.path.insert(0,str(ROOT/'scripts/inference'))
PLAN = [('digits','7193058264'),('digits','008811'),
        ('alphabet','VXQDBWTGPKFAC'),('alphabet','OINRJHUZLSEMY'),
        ('words','CLOUD'),('words','GREEN'),('sentence','WE CAN DRAW')]
CHANNELS = 'ax ay az gx gy gz'.split()


def warnings(x, seen):
    """Review signals only. Never repair or exclude data using these thresholds."""
    flags = []
    for i, row in enumerate(x):
        key = tuple(row[1:])
        if np.allclose(row[1:], [20.226215,.057461,7.435369,-4.296441,.272858],atol=1e-6,rtol=0):
            flags.append([i+1,'known repeated pattern ay through gz'])
        if key in seen and np.linalg.norm(row[3:]) > .3:
            flags.append([i+1,'five repeated axes during motion'])
        seen.add(key)
        for j,v in enumerate(row):
            if abs(v) > (25 if j<3 else 5):
                flags.append([i+1,CHANNELS[j]+' high magnitude'])
            if 0<i<len(x)-1 and min(abs(v-x[i-1,j]),abs(v-x[i+1,j])) > (12 if j<3 else 3):
                flags.append([i+1,CHANNELS[j]+' abrupt change'])
    for j,name in enumerate(CHANNELS):
        if np.ptp(x[:,j])==0:
            flags.append([0,name+' constant'])
    return flags


class Trace:
    def __init__(self,port):
        self.port=port
        self.rows=[]
        self.phase='sync'
        self.start=time.monotonic()

    def __getattr__(self,key):
        return getattr(self.port,key)

    def readline(self):
        raw=self.port.readline()
        self.rows.append((self.phase,time.monotonic()-self.start,raw))
        return raw

    def save(self,path):
        counts=Counter()
        with path.open('x',newline='') as f:
            w=csv.writer(f)
            w.writerow(['phase','host_s','event','raw_hex','text'])
            for phase,t,raw in self.rows:
                line=raw.rstrip().decode('ascii','backslashreplace')
                event=''
                if not raw:
                    event='timeout'
                elif not raw.endswith(b'\n'):
                    event='partial'
                elif line.startswith(('ERROR,','SENSOR_RECOVERY','MPU6050_STREAM_READY','sample,')):
                    event=','.join(line.split(',')[:2]) if line.startswith('ERROR,') else line.split(',')[0]
                elif len(line.split(','))!=8:
                    event='malformed'
                if event:
                    counts[phase+' '+event]+=1
                w.writerow([phase,t,event,raw.hex(),line])
        return dict(counts)


def metrics(rows):
    ok=[r for r in rows if not r['error']]
    scored=[r for r in ok if 'correct' in r]
    n=len(scored)
    return dict(attempts=len(rows),accepted=len(ok),rejected=len(rows)-len(ok),
                acceptance_pct=round(100*len(ok)/len(rows),2) if rows else None,
                flagged=sum(bool(r['warnings']) for r in ok),scored=n,
                correct=sum(r['correct'] for r in scored),
                top1_pct=round(100*sum(r['correct'] for r in scored)/n,2) if n else None,
                top3_correct=sum(r['in_top3'] for r in scored),
                **{k+'_correct':sum(r[k+'_prediction']==r['target'] for r in scored)
                   for k in ['rf','cnn','dtw']})


def run(port,fd,models,out,summary,plan):
    from live_triggered_digits import ready,capture
    rows=[]
    seen=set()
    for block,(kind,target) in enumerate(plan,1):
        model=models['digits' if kind=='digits' else 'letters']
        print(f'\nBlock {block}/{len(plan)}   {target}   spaces supplied')
        result=dict(kind=kind,target=target,prediction='',exact=None)
        summary['blocks'].append(result)
        chars=target.replace(' ','')
        i=0
        while i<len(chars):
            expected=chars[i]
            trace=Trace(port)
            stem=f'attempt_{len(rows)+1:03d}'
            name=stem+'.csv'
            try:
                last,when=ready(trace,fd,f'{i+1}/{len(chars)} Draw {expected}')
                trace.phase='capture'
                x,duration,error=capture(trace,fd,last,when,out/name)
            finally:
                events=trace.save(out/(stem+'.trace.csv'))
            row=dict(file=name,kind=kind,block=block,position=i+1,target=expected,
                     error=error,seconds=duration,events=events,warnings=[])
            rows.append(row)
            try:
                if error:
                    print('REJECTED',error,events,'Retry this position.')
                else:
                    row['warnings']=warnings(x,seen)
                    if row['warnings']:
                        print('REVIEW (included in score)',row['warnings'][:5])
                    start=time.monotonic()
                    r=model.predict(x)
                    pred=r['prediction']
                    row.update(r,inference_s=time.monotonic()-start,correct=pred==expected,
                               in_top3=expected in dict(r['top_3']))
                    if target[len(result['prediction'])]==' ':
                        result['prediction']+=' '
                    result['prediction']+=pred
                    i+=1
                    if i==len(chars):
                        result['exact']=result['prediction']==target
                    print(result['prediction'],'  Top 3',' '.join(f'{k} {v:.3f}' for k,v in r['top_3']),
                          ' margin',round(r['margin'],3))
            finally:
                with (out/'attempts.jsonl').open('a') as f:
                    print(json.dumps(row),file=f)
                summary['overall']=metrics(rows)
                summary['by_task']={k:metrics([r for r in rows if r['kind']==k])
                                    for k in sorted({r['kind'] for r in rows})}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--final',action='store_true')
    mode.add_argument('--sequence',help='digits only or uppercase words')
    ap.add_argument('--port')
    args=ap.parse_args()
    plan=PLAN
    if args.sequence is not None:
        seq=' '.join(args.sequence.upper().split())
        if seq and set(seq)<=set(string.digits):
            plan=[('digits',seq)]
        elif seq and set(seq)<=set(ALPHABET+' '):
            plan=[('letters',seq)]
        else:
            ap.error('Supply only digits or only letters and spaces')
    import serial
    from ensemble_50ms import GestureEnsemble
    def configs():
        files={}
        if any(k!='digits' for k,t in plan):
            files['letters']=verify()
        if any(k=='digits' for k,t in plan):
            from recognize_continuous_numbers_50ms import validate_frozen_model
            files['digits'],_=validate_frozen_model()
        return files
    paths=configs()
    models={k:GestureEnsemble(p) for k,p in paths.items()}
    for k,m in models.items():
        if not np.allclose(m.weights,[.81,.09,.10] if k=='digits' else WEIGHTS,atol=1e-8,rtol=0):
            raise RuntimeError('Unexpected weights')
    print('Models loaded:',list(models))
    if args.check:
        return
    ports=sorted(glob.glob('/dev/cu.usbmodem*')+glob.glob('/dev/cu.usbserial*'))
    if not args.port and len(ports)!=1:
        ap.error('Specify --port DEVICE. Detected '+str(ports))
    port=args.port or ports[0]
    fd=sys.stdin.fileno()
    old=termios.tcgetattr(fd)
    out=ROOT/'results/continuous_50ms/live_gestures_v2'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print('Saving',out)
    summary=dict(status='interrupted',plan=plan,blocks=[],supplied_spaces=True,port=port,
                 weights={k:m.weights.tolist() for k,m in models.items()},integrity_after=False,
                 config_hashes={k:hashlib.sha256(Path(p).read_bytes()).hexdigest() for k,p in paths.items()})
    try:
        with serial.Serial(port,115200,timeout=.12) as ser:
            tty.setcbreak(fd)
            run(ser,fd,models,out,summary,plan)
            summary['status']='complete'
    except KeyboardInterrupt:
        summary['status']='stopped'
    finally:
        termios.tcsetattr(fd,termios.TCSAFLUSH,old)
        try:
            if configs()!=paths:
                raise RuntimeError('Frozen paths changed')
            summary['integrity_after']=True
        finally:
            (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
            for b in summary['blocks']:
                print(b['target'],'->',b['prediction'])
            for k,v in summary.get('by_task',{}).items():
                print(k,v)
            print('FINAL',summary['status'],summary.get('overall',{}),'Saved',out)


if __name__=='__main__':
    main()
