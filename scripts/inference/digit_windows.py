"""Offline diagnostics for 3ce8834. Run from project root. --audit-only skips inference."""
import sys, argparse, json, hashlib
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment

root=Path('results/continuous_50ms')
run=root/'segmentation_sweep_v1/20261226_003507_606726'
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def check(condition,msg):
    if not condition: raise RuntimeError(msg)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only',action='store_true')
    infer=not parser.parse_args().audit_only
    hashes=json.loads((run/'manifest.json').read_text())['input_hashes']
    for name in ['manifest.json','segments.csv','cer.csv']:
        hashes[str(run/name)]=sha(run/name)
    def verify():
        for p,h in hashes.items():check(sha(p)==h,'Source mismatch: '+p)
    verify()
    segments=pd.read_csv(run/'segments.csv',dtype={'prediction':str})
    cer=pd.read_csv(run/'cer.csv',dtype=str)
    if infer:
        sys.path.insert(0,str(Path('scripts/inference').resolve()))
        from recognize_continuous_numbers_50ms import validate_frozen_model
        from ensemble_50ms import GestureEnsemble
        cfg,_=validate_frozen_model()
        model=GestureEnsemble(cfg)
    rows=[]; tests=[]; extras=[]
    for session,group in segments.groupby('session'):
        folder=Path('data/continuous_50ms_annotated_v1')/session
        short=session.split('/')[0]
        stream=pd.read_csv(folder/'stream.csv')
        ann=pd.read_csv(folder/'annotations.csv',dtype={'label':str})
        t=stream.host_seconds.to_numpy()
        X=stream[['ax','ay','az','gx','gy','gz']].to_numpy(float)
        cache={}
        def predict(k):
            if k not in cache:
                check(0<=k<=len(X)-80,'Invalid window')
                r=model.predict(X[k:k+80])
                cache[k]=dict(ensemble=str(r['prediction']),rf=str(r['rf_prediction']),
                              cnn=str(r['cnn_prediction']),dtw=str(r['dtw_prediction']),score=float(r['score']))
            return cache[k]
        for method,d in group.groupby('method'):
            d=d.reset_index(drop=True)
            saved=cer[(cer.session==short)&(cer.method==method)].iloc[0]
            check(''.join(d.prediction)==saved.output and ''.join(ann.label)==saved.target,'Output mismatch')
            s,e=d.start.to_numpy()[:,None],d.end.to_numpy()[:,None]
            a,b=ann.start_host_seconds.to_numpy(),ann.end_host_seconds.to_numpy()
            overlap=np.maximum(0,np.minimum(e,b)-np.maximum(s,a))
            iou=overlap/(e-s+b-a-overlap)
            x,y=linear_sum_assignment(-((iou>=.30)*100+iou))
            matches={j:i for i,j in zip(x,y) if iou[i,j]>=.30}
            for i in set(range(len(d)))-set(matches.values()):
                extras.append(dict(session=short,method=method,**d.iloc[i].drop('session').drop('method').to_dict()))
            for j,label in enumerate(ann.label):
                i=matches.get(j)
                common=dict(session=short,gesture=j+1,label=label)
                row=dict(**common,method=method,pred='miss',correct=False)
                if i is not None:
                    r=d.iloc[i]
                    k=int(np.argmin(abs(t-r.window_start)))
                    check(abs(t[k]-r.window_start)<1e-5 and k+80<=len(t),'Bad timestamp')
                    coverage=((t[k:k+80]>=a[j])&(t[k:k+80]<b[j])).sum()/((t>=a[j])&(t<b[j])).sum()
                    row.update(pred=r.prediction,correct=r.prediction==label,score=r.score,
                               offset=t[k]-a[j],coverage=coverage,iou=iou[i,j])
                rows.append(row)
                if infer and method=='pooled':
                    positions=[('manual%+d'%v,int(np.searchsorted(t,a[j]))+v) for v in [-10,-5,0,5,10]]
                    if i is not None:positions.append(('selected',k))
                    for name,left in positions:
                        p=predict(left)
                        if name=='selected':check(p['ensemble']==row['pred'],'Archived prediction mismatch: '+short+' '+str(j+1))
                        tests.append(dict(**common,window=name,offset=t[left]-a[j],**p))
        print('Checked',short,flush=True)
    audit=pd.DataFrame(rows)
    print(audit.groupby(['label','method']).correct.sum().unstack().assign(total=audit[audit.method=='pooled'].groupby('label').size()))
    print(audit[(audit.method=='pooled')&(~audit.correct | (audit.label=='1'))].round(3).to_string(index=False))
    if infer:
        validate_frozen_model()
        sweep=pd.DataFrame(tests)
        print('Digit 1 predictions across offsets in samples')
        print(sweep[sweep.label=='1'].pivot(index=['session','gesture'],columns='window',values='ensemble').to_string())
        for label,subset in [('All',sweep),('1',sweep[sweep.label=='1']),('7',sweep[sweep.label=='7'])]:
            tab=subset[['ensemble','rf','cnn','dtw']].eq(subset.label,axis=0).groupby(subset.window).sum()
            tab['tested']=subset.groupby('window').size()
            print('Correct counts for',label);print(tab.to_string())
    verify()
    out=root/'digit_windows_v1'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    audit.to_csv(out/'audit.csv',index=False)
    pd.DataFrame(extras).to_csv(out/'extras.csv',index=False)
    if infer:sweep.to_csv(out/'window_predictions.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(development_only=True,source_hashes=hashes,script_hash=sha(__file__),inference=infer),indent=2))
    print('Saved:',out)
if __name__=='__main__':main()
