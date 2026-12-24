from pathlib import Path
from datetime import datetime
import argparse
import json
import hashlib
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
from ensemble_50ms import GestureEnsemble
from recognize_continuous_numbers_50ms import validate_frozen_model, edit_distance

CHANNELS = ['ax','ay','az','gx','gy','gz']
DEFAULT = 'data/continuous_50ms_annotated_v1/ANN_NUM_01/20261223_153017'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', default=DEFAULT)
    args = parser.parse_args()
    source = (ROOT / args.session).resolve()
    files = [source / n for n in ('stream.csv','annotations.csv','annotation_summary.json','sensor_events.csv')]
    config, protected = validate_frozen_model()
    protected = dict(protected)
    protected.update({p: sha(p) for p in files})
    meta = json.loads(files[2].read_text())
    require(meta['stream_validation_pass'] and meta['annotation_validation_pass'], 'Session did not pass validation')
    df = pd.read_csv(files[0])
    ann = pd.read_csv(files[1], dtype={'label':str}).sort_values('start_host_seconds').reset_index(drop=True)
    require(len(pd.read_csv(files[3])) == 0, 'Sensor events present')
    target = ''.join(ann.label)
    require(target == str(meta['target']) and len(ann) == meta['completed_annotations'], 'Annotation labels/count mismatch')
    X = df[CHANNELS].to_numpy(float)
    t = df.host_seconds.to_numpy(float)
    d = df.t_ms.to_numpy(float)
    require(len(X) >= 80 and np.isfinite(X).all() and np.isfinite(t).all() and np.isfinite(d).all(), 'Invalid samples')
    require(np.all(np.diff(df['sample']) == 1) and np.all((np.diff(d)>=45)&(np.diff(d)<=55)), 'Device timing discontinuity')
    require(np.all(np.diff(t)>0) and np.sum(np.diff(t)<.010)<=2, 'Host timing discontinuity')
    require(abs((t[-1]-t[0])-(d[-1]-d[0])/1000)<=max(.5,.01*(t[-1]-t[0])), 'Timeline mismatch')
    require(not np.any(np.all(X[:,:3]==0,axis=1)), 'Zero acceleration packet')
    starts = ann.start_host_seconds.to_numpy(float)
    ends = ann.end_host_seconds.to_numpy(float)
    require(np.isfinite(starts).all() and np.isfinite(ends).all() and np.all(ends>starts) and np.all(starts[1:]>=ends[:-1]) and starts[0]>=t[0] and ends[-1]<=t[-1], 'Invalid annotation boundaries')
    # Use a quiet-tail gravity estimate, fixed thresholds from the earlier segmentation study.
    tail = X[t>ends[-1]+2,:3]
    require(len(tail)>=20, 'Need at least one second of post-sequence baseline')
    gravity = float(np.median(np.linalg.norm(tail,axis=1)))
    a = pd.Series(np.abs(np.linalg.norm(X[:,:3],axis=1)-gravity)).rolling(5,min_periods=1).mean().to_numpy()
    g = pd.Series(np.linalg.norm(X[:,3:],axis=1)).rolling(5,min_periods=1).mean().to_numpy()
    active = (a>=.5)|(g>=.4)
    model = GestureEnsemble(config)
    rows=[]
    for i, item in ann.iterrows():
        s,e=starts[i],ends[i]
        inside=np.flatnonzero((t>=s)&(t<=e))
        require(len(inside)>0, 'Empty annotation')
        hits=inside[active[inside]]
        lower=int(np.searchsorted(t,ends[i-1],side='right')) if i else 0
        upper=int(np.searchsorted(t,starts[i+1],side='left')) if i+1<len(ann) else len(t)
        require(upper-lower>=80,'Insufficient isolated samples')
        # Methods use no target label information to choose windows.
        offsets={'annotation_start':inside[0]-5,'annotation_center':int((inside[0]+inside[-1]-79)//2)}
        if len(hits):
            offsets['activity_start']=hits[0]-5
            offsets['activity_center']=int((hits[0]+hits[-1]-79)//2)
        else:
            offsets['activity_start']=offsets['annotation_start']
            offsets['activity_center']=offsets['annotation_center']
        for method, proposed in offsets.items():
            left=int(np.clip(proposed,lower,upper-80)); right=left+80
            result=model.predict(X[left:right])
            rows.append({'digit':item.label,'method':method,'annotation_duration_s':e-s,'window_start_s':t[left],'window_end_s':t[right-1], 'annotation_coverage':float(np.mean((inside>=left)&(inside<right))), 'active_coverage':float(np.mean((hits>=left)&(hits<right))) if len(hits) else None,'active_samples':len(hits),'activity_fallback':bool(not len(hits) and method.startswith('activity')),'prediction':result['prediction'],'score':result['score'],'margin':result['margin'],'rf_prediction':result['rf_prediction'],'cnn_prediction':result['cnn_prediction'],'dtw_prediction':result['dtw_prediction'],'top_3':json.dumps(result['top_3'])})
    table=pd.DataFrame(rows)
    summary=[]
    for method, group in table.groupby('method',sort=False):
        predicted=''.join(group.prediction)
        summary.append({'method':method,'target':target,'output':predicted,'CER_percent':100*edit_distance(target,predicted)/len(target),'ensemble_correct':int((group.prediction==group.digit).sum()),'RF_correct':int((group.rf_prediction==group.digit).sum()),'CNN_correct':int((group.cnn_prediction==group.digit).sum()),'DTW_correct':int((group.dtw_prediction==group.digit).sum()),'mean_active_coverage':group.active_coverage.mean()})
    for p,h in protected.items():
        require(sha(p)==h,f'Protected file changed: {p}')
    out=ROOT/'results/continuous_50ms/annotation_guided_v1'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    table.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps({'source':str(source.relative_to(ROOT)),'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in files},'frozen_config':str(config),'protected_hashes':{str(p):h for p,h in protected.items()},'gravity_reference':gravity,'thresholds':[.5,.4],'window_samples':80,'formal_evaluation_approved':False},indent=2))
    print('\nANNOTATION-GUIDED RESULTS (DEVELOPMENT ONLY)')
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print('\nFROZEN MODEL AND SOURCE INTEGRITY: PASS')
    print('Saved:',out)

if __name__=='__main__':
    main()
