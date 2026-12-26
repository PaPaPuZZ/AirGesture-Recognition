"""From repo root: python segment_sweep.py [--cer]. Offline development only."""
import argparse, hashlib, itertools, json, sys
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sessions=['ANN_NUM_03/20261224_102353','ANN_NUM_04/20261225_011407',
          'ANN_NUM_05/20261224_224839','ANN_NUM_06/20261225_231400']
base=(.35,.25,28,20)
grid=list(itertools.product([.25,.35,.45,.55],[.20,.25,.30,.35,.40],[6,10,14,18,22,28],[12,20,28]))
keys=['accel','gyro','gap','min_samples']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def segment(a,g,c):
    A,G,gap,m=c
    h=np.flatnonzero((a>=A)|(g>=G))
    return [(int(q[0]),int(q[-1])) for q in np.split(h,np.where(np.diff(h)>gap+1)[0]+1)
            if len(q)>=5 and q[-1]-q[0]+1>=m]
def metrics(t,det,ref):
    s,e=np.array([(t[i],t[j]) for i,j in det]).reshape(-1,2).T
    u,v=ref.T
    inter=np.maximum(0,np.minimum(e[:,None],v)-np.maximum(s[:,None],u))
    iou=inter/((e-s)[:,None]+(v-u)-inter)
    valid=iou>=.30
    x,y=linear_sum_assignment(-(valid*100+iou))
    good=valid[x,y]
    n=int(good.sum())
    substantial=inter>=.5
    return dict(detected=len(det),matched=n,miss=len(ref)-n,extra=len(det)-n,
        merges=int((substantial.sum(1)>1).sum()),splits=int((substantial.sum(0)>1).sum()),
        overlap=float(iou[x[good],y[good]].sum()),after=int((s>=v[-1]).sum()))
def rank(rows):
    r=rows.groupby(keys).sum(numeric_only=True)
    r['errors']=r.miss+r.extra
    r['mixed']=r.merges+r.splits
    return r.sort_values(['errors','mixed','overlap'],ascending=[True,True,False])
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cer',action='store_true',help='also run the frozen ensemble on baseline and selected settings')
    args=parser.parse_args()
    data={}; hashes={}; rows=[]; detections={}
    for name in sessions:
        d=Path('data/continuous_50ms_annotated_v1')/name
        for file in ('stream.csv','annotations.csv','annotation_summary.json','sensor_events.csv'):
            hashes[str(d/file)]=digest(d/file)
        meta=json.loads((d/'annotation_summary.json').read_text())
        df=pd.read_csv(d/'stream.csv')
        ann=pd.read_csv(d/'annotations.csv',dtype={'label':str})
        t=df.host_seconds.to_numpy(float)
        X=df[['ax','ay','az','gx','gy','gz']].to_numpy(float)
        ref=ann[['start_host_seconds','end_host_seconds']].to_numpy(float)
        target=''.join(ann.label)
        if not (meta['stream_validation_pass'] and meta['annotation_validation_pass']
                and pd.read_csv(d/'sensor_events.csv').empty and target==str(meta['target'])
                and len(target)==10 and np.all(np.diff(df['sample'])==1)
                and np.isfinite(X).all() and np.all(np.diff(t)>0) and np.all(np.diff(ref.ravel())>0)):
            raise ValueError('Invalid recording '+name)
        data[name]=(t,X,target,ref)
        smooth=lambda z: pd.Series(z).rolling(5,min_periods=1).mean().to_numpy()
        mag=np.linalg.norm(X[:,:3],axis=1)
        a=smooth(abs(mag-np.median(mag)))
        g=smooth(np.linalg.norm(X[:,3:],axis=1))
        for c in grid:
            det=segment(a,g,c)
            detections[name,c]=det
            rows.append(dict(session=name,**dict(zip(keys,c)),**metrics(t,det,ref)))
    table=pd.DataFrame(rows)
    ranks=rank(table)
    best=ranks.index[0]
    folds={name:rank(table[table.session!=name]).index[0] for name in sessions}
    print('Settings: acceleration, gyro, gap samples, minimum length')
    print('Baseline',base,'  Pooled development choice',best)
    report=[]; detail=[]; outputs=[]
    if args.cer:
        sys.path.insert(0,str(Path('scripts/inference').resolve()))
        from recognize_continuous_numbers_50ms import validate_frozen_model,edit_distance
        from ensemble_50ms import GestureEnsemble
        config,_=validate_frozen_model()
        model=GestureEnsemble(config)
    for name,(t,X,target,ref) in data.items():
        cache={}
        for method,c in [('baseline',base),('pooled',best),('held_out',folds[name])]:
            det=detections[name,c]
            report.append(dict(session=name.split('/')[0],method=method,**dict(zip(keys,c)),**metrics(t,det,ref)))
            digits=[]
            for i,j in det:
                row=dict(session=name,method=method,start=t[i],end=t[j])
                if args.cer:
                    start=max(0,min(i-5,len(X)-80))
                    center=max(0,min((i+j-79)//2,len(X)-80))
                    end=max(0,min(j-79,len(X)-80))
                    candidates=sorted({max(0,min(b+k,len(X)-80)) for b in (start,center,end) for k in (-10,0,10)})
                    for b in candidates:
                        if b not in cache:cache[b]=model.predict(X[b:b+80])
                    left=max(candidates,key=lambda b:cache[b]['score'])
                    pred=cache[left]
                    digits.append(str(pred['prediction']))
                    row.update(window_start=t[left],prediction=digits[-1],score=pred['score'])
                detail.append(row)
            if args.cer:
                out=''.join(digits)
                outputs.append(dict(session=name.split('/')[0],method=method,target=target,output=out,
                                    CER_percent=100*edit_distance(target,out)/len(target)))
    if args.cer:validate_frozen_model()
    if any(digest(Path(p))!=h for p,h in hashes.items()):raise RuntimeError('Source changed')
    out=Path('results/continuous_50ms/segmentation_sweep_v1')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    summary=pd.DataFrame(report)
    print(summary.round(3).to_string(index=False))
    print(summary.groupby('method')[['matched','miss','extra','merges','splits','after']].sum())
    summary.to_csv(out/'summary.csv',index=False)
    table.to_csv(out/'grid.csv',index=False)
    pd.DataFrame(detail).to_csv(out/'segments.csv',index=False)
    if args.cer:
        scores=pd.DataFrame(outputs)
        print(scores.to_string(index=False));print(scores.groupby('method').CER_percent.mean())
        scores.to_csv(out/'cer.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(input_hashes=hashes,script_hash=digest(Path(__file__)),
        development_only=True,formal_evaluation_approved=False,cer=args.cer,minimum_iou=.30,
        merge_split_overlap_seconds=.5,ranking='min miss+extra, then merges+splits, then max summed matched IoU',
        gravity='whole recording median',smoothing_samples=5,min_active=5),indent=2))
    print('Saved:',out)
if __name__=='__main__':main()
