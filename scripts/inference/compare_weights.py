"""Offline development. Run python ~/Downloads/compare_weights.py from the repo root."""
import sys, json, hashlib, copy
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

root=Path('results/continuous_50ms')
sweep=root/'segmentation_sweep_v1/20261226_003507_606726'
audit=root/'digit_windows_v1/20261226_011003_407342'
weights={'original':[.81,.09,.10],'RF50':[.50,.30,.20],'CNN50':[.30,.50,.20],
         'CNN65':[.20,.65,.15],'equal':[1/3]*3,'DTW40':[.30,.30,.40],'CNN100':[0.,1.,0.]}
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class RecordScores:
    """Observe the validated components at the original model's fusion step on a shallow copy."""
    def __init__(self,w): self.w=w.copy()
    def __matmul__(self,components):
        self.matrix=components.copy()
        return self.w @ components

def candidates(i,j,n):
    clip=lambda a:max(0,min(int(a),n-80))
    anchors=(clip(i-5),clip((i+j-79)//2),clip(j-79))
    return sorted({clip(a+k) for a in anchors for k in (-10,0,10)})

def match(d,ann):
    s,e=d.start.to_numpy()[:,None],d.end.to_numpy()[:,None]
    a,b=ann.start_host_seconds.to_numpy(),ann.end_host_seconds.to_numpy()
    inter=np.maximum(0,np.minimum(e,b)-np.maximum(s,a))
    iou=inter/(e-s+b-a-inter)
    x,y=linear_sum_assignment(-((iou>=.30)*100+iou))
    return {i:j for i,j in zip(x,y) if iou[i,j]>=.30}

def main():
    if not (audit/'manifest.json').exists():sys.exit('Run from AirGesture-Recognition at commit 7c4ab5f or later.')
    sys.path.insert(0,str(Path('scripts/inference').resolve()))
    from recognize_continuous_numbers_50ms import validate_frozen_model,edit_distance
    from ensemble_50ms import GestureEnsemble
    hashes=json.loads((audit/'manifest.json').read_text())['source_hashes']
    for p in [audit/'window_predictions.csv',audit/'manifest.json',Path(__file__)]:
        hashes[str(p)]=sha(p)
    def verify():
        for p,h in hashes.items():check(sha(p)==h,'Input differs from archive: '+p)
    verify()
    config,_=validate_frozen_model()
    original=GestureEnsemble(config)
    check(np.allclose(original.weights,weights['original']),'Unexpected baseline')
    probe=copy.copy(original)
    probe.weights=RecordScores(original.weights)
    classes=[str(c) for c in original.classes]
    df=pd.read_csv(sweep/'segments.csv',dtype={'prediction':str})
    previous=pd.read_csv(sweep/'cer.csv',dtype=str)
    archived=pd.read_csv(audit/'window_predictions.csv',dtype={'cnn':str,'ensemble':str,'label':str})
    rows=[]; details=[]; raw=[]
    for session,group in df.groupby('session'):
        short=session.split('/')[0]
        folder=Path('data/continuous_50ms_annotated_v1')/session
        ann=pd.read_csv(folder/'annotations.csv',dtype={'label':str})
        target=''.join(ann.label)
        stream=pd.read_csv(folder/'stream.csv')
        X=stream[['ax','ay','az','gx','gy','gz']].to_numpy(float)
        t=stream.host_seconds.to_numpy()
        cache={}
        def index(ts):
            k=int(np.argmin(abs(t-ts)))
            check(abs(t[k]-ts)<1e-5,'Timestamp mismatch')
            return k
        def evaluate(k):
            if k in cache:return cache[k]
            probe.weights.matrix=None
            result=probe.predict(X[k:k+80])
            M=probe.weights.matrix
            check(M is not None and M.shape==(3,len(classes)),'Unexpected ensemble implementation')
            raw.append(dict(session=session,left=k,start=t[k],components=M.tolist()))
            cache[k]={}
            for name,w in weights.items():
                scores=np.array(w) @ M
                ix=int(np.argmax(scores))
                cache[k][name]=(classes[ix],float(scores[ix]))
            check(cache[k]['original'][0]==str(result['prediction']),'Original fusion mismatch')
            return cache[k]
        for mode in ('pooled','held_out'):
            d=group[group.method==mode].reset_index(drop=True)
            ref=previous[(previous.session==short)&(previous.method==mode)].iloc[0]
            matches=match(d,ann)
            segments=[]
            for i,r in d.iterrows():
                fixed=index(r.window_start)
                opts=candidates(index(r.start),index(r.end),len(t))
                check(fixed in opts,'Archived window outside candidate set')
                for k in opts:evaluate(k)
                check(cache[fixed]['original'][0]==r.prediction and abs(cache[fixed]['original'][1]-r.score)<1e-4,'Cannot reproduce archived scores for '+short)
                if mode=='pooled' and i in matches:
                    old=archived[(archived.session==short)&(archived.window=='selected')&(archived.gesture==matches[i]+1)].iloc[0]
                    check(cache[fixed]['CNN100'][0]==old.cnn,'CNN mismatch')
                segments.append((fixed,opts))
            for policy in ('fixed','reselect'):
                for name in weights:
                    output=[]; correct=ones=sevens=moved=0
                    for i,(fixed,opts) in enumerate(segments):
                        k=fixed if policy=='fixed' else max(opts,key=lambda x:cache[x][name][1])
                        digit,score=cache[k][name]
                        output.append(digit)
                        moved+=int(k!=fixed)
                        j=matches.get(i)
                        label=ann.label.iloc[j] if j is not None else ''
                        correct+=int(digit==label)
                        ones+=int(digit==label=='1')
                        sevens+=int(digit==label=='7')
                        details.append(dict(session=short,mode=mode,policy=policy,model=name,segment=i+1,
                            gesture=j+1 if j is not None else '',label=label,left=k,start=t[k],digit=digit,score=score))
                    output=''.join(output)
                    dist=edit_distance(target,output)
                    if name=='original':
                        check(target==ref.target and output==ref.output and moved==0,'Failed to reproduce '+short+' '+mode)
                    rows.append(dict(session=short,mode=mode,policy=policy,model=name,target=target,output=output,
                        edits=dist,total=len(target),correct=correct,ones=ones,sevens=sevens,moved=moved))
        print('Reproduced',short,'| unique windows:',len(cache),flush=True)
    verify()
    validate_frozen_model()
    table=pd.DataFrame(rows)
    summary=table.groupby(['mode','policy','model'],sort=False)[['edits','total','correct','ones','sevens','moved']].sum()
    summary['CER_pct']=100*summary.edits/summary.total
    out=root/'weight_comparison_v1'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    summary.to_csv(out/'summary.csv')
    table.to_csv(out/'sessions.csv',index=False)
    pd.DataFrame(details).to_csv(out/'predictions.csv',index=False)
    (out/'component_scores.json').write_text(json.dumps(dict(classes=classes,order=['RF','CNN','DTW'],windows=raw)))
    (out/'manifest.json').write_text(json.dumps(dict(weights=weights,hashes=hashes,development_only=True,formal_evaluation_approved=False),indent=2))
    print('Original outputs reproduced. Correct /40, ones /7, sevens /6. CER includes extras and misses.')
    print(summary.to_string())
    print('Saved:',out)
if __name__=='__main__':main()
