#!/usr/bin/env python3
"""Fixed vertical A-Z CNN: grouped validation and offline certification replay."""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report, confusion_matrix

LETTERS = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
COLS = [f'value_{t}_{c}' for t in range(100) for c in range(6)]
STAMPS = ['20261212_181756', '20261212_192604']

def require(condition, message):
    if not condition:
        raise ValueError(message)

def load(path):
    df = pd.read_csv(path)
    require(set(df.orientation_id) == {'BOARD_FACE_VERTICAL'}, f'{path}: wrong orientation')
    require(set(df.protocol_id) == {'MPU6050_100X6_40MS_4S'}, f'{path}: wrong protocol')
    require((pd.to_numeric(df.sample_interval_ms) == 40).all() and (pd.to_numeric(df.window_seconds) == 4).all(), f'{path}: wrong timing')
    require(set(df.actual) == set(LETTERS) and len(df) == 130 and (df.actual.value_counts() == 5).all(), f'{path}: expected five trials per letter')
    require(not df.duplicated(['actual','trial_number']).any(), f'{path}: duplicate trial IDs')
    x = df[COLS].to_numpy(dtype=np.float32)
    require(np.isfinite(x).all(), f'{path}: nonfinite sensor values')
    require(not pd.DataFrame(x).duplicated().any(), f'{path}: duplicate sensor rows')
    y = np.array([LETTERS.index(v) for v in df.actual])
    return df, x.reshape(-1,100,6), y

def build(x, seed):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    norm = tf.keras.layers.Normalization(axis=-1)
    norm.adapt(x)
    model = tf.keras.Sequential([
        tf.keras.layers.Input((100,6)), norm,
        tf.keras.layers.Conv1D(32,5,activation='relu'),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(64,3,activation='relu'),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64,activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(26,activation='softmax')])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def metrics(y,p):
    return {'correct': int((y==p).sum()), 'attempts': len(y), 'accuracy': float(accuracy_score(y,p)), 'balanced_accuracy': float(balanced_accuracy_score(y,p)), 'macro_f1': float(f1_score(y,p,labels=np.arange(26),average='macro',zero_division=0))}

def report(name,y,p,out):
    m=metrics(y,p)
    print(f"{name}: {m['correct']}/{m['attempts']} | accuracy={m['accuracy']:.4f} | macro F1={m['macro_f1']:.4f}",flush=True)
    pd.DataFrame(confusion_matrix(y,p,labels=np.arange(26)),index=LETTERS,columns=LETTERS).to_csv(out/f'{name}_confusion.csv')
    (out/f'{name}_report.txt').write_text(classification_report(y,p,labels=np.arange(26),target_names=LETTERS,zero_division=0))
    return {'evaluation':name,**m}

def prediction_frame(df,p,prob):
    result=df[['actual','trial_number']].copy()
    result['prediction']=[LETTERS[i] for i in p]
    result['correct']=result.actual==result.prediction
    result['confidence']=prob.max(axis=1)
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=60,help='Fixed in advance; no held-out early stopping')
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    require(args.epochs>0,'epochs must be positive')
    root=Path(__file__).resolve().parents[2]
    data=root/'data/letters/board_pose_study_40ms'
    cert=root/'results/letters/board_pose_study_40ms/vertical_multisession/certification'
    out=root/'results/letters/board_pose_study_40ms/vertical_cnn'/f'epochs_{args.epochs}_seed_{args.seed}'
    require(not out.exists(),f'Output already exists: {out}; preserve it or choose a new run explicitly')
    frames=[]; xs=[]; ys=[]; groups=[]; inputs=[]
    for n in ['01','02','03']:
        files=list(data.glob(f'letters_A_Z_40ms_*AZ40_FACE_VERTICAL_{n}_BOARD_FACE_VERTICAL.csv'))
        require(len(files)==1,f'Expected exactly one session {n} file, found {files}')
        df,x,y=load(files[0]); require(df.session_id.nunique()==1,f'{files[0]}: mixed sessions')
        df['source_file']=files[0].name
        frames.append(df); xs.append(x); ys.append(y); groups.extend([str(df.session_id.iloc[0])]*len(y)); inputs.append(files[0])
    X=np.concatenate(xs); y=np.concatenate(ys); g=np.array(groups); df=pd.concat(frames,ignore_index=True)
    require(len(set(g))==3,'Expected three distinct session IDs')
    require(not pd.DataFrame(X.reshape(-1,600)).duplicated().any(),'Duplicate across training sessions')
    tests=[]; seen={row.tobytes() for row in X.reshape(-1,600)}
    for stamp in STAMPS:
        raw=cert/f'letters_A_Z_40ms_vertical_{stamp}_raw.csv'
        results=cert/f'letters_A_Z_40ms_vertical_{stamp}_results.csv'
        d,z,t=load(raw); rf=pd.read_csv(results)
        require(len(rf)==130 and not rf.duplicated(['actual','trial_number']).any(),f'{results}: invalid trial keys')
        aligned=d[['actual','trial_number']].merge(rf[['actual','trial_number','prediction']],on=['actual','trial_number'],how='left',validate='one_to_one')
        require(aligned.prediction.isin(LETTERS).all(),f'{results}: missing or invalid predictions')
        for row in z.reshape(-1,600):
            key=row.tobytes(); require(key not in seen,'Duplicate across training/certification recordings'); seen.add(key)
        tests.append((stamp,d,z,t,aligned.prediction.to_numpy())); inputs.extend([raw,results])
    out.mkdir(parents=True)
    manifest={'epochs':args.epochs,'seed':args.seed,'tensorflow':tf.__version__,'classes':LETTERS,'inputs':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('DATASET VALIDATION: PASS | training:',X.shape,'| sessions:',len(set(g)),'| replay rows:',sum(len(t[3]) for t in tests),flush=True)
    oof=np.zeros((len(y),26),dtype=np.float32); summary=[]
    for fold,(tr,te) in enumerate(LeaveOneGroupOut().split(X,y,g),1):
        print(f'FOLD {fold}: held out {g[te[0]]} | train={len(tr)} test={len(te)}',flush=True)
        model=build(X[tr],args.seed+fold)
        h=model.fit(X[tr],y[tr],epochs=args.epochs,batch_size=16,verbose=0)
        pd.DataFrame(h.history).to_csv(out/f'fold_{fold}_history.csv',index=False)
        oof[te]=model.predict(X[te],verbose=0)
        summary.append(report(f'fold_{fold}',y[te],oof[te].argmax(1),out))
    p=oof.argmax(1); summary.append(report('session_holdout',y,p,out))
    pred=prediction_frame(df,p,oof); pred['session_id']=g; pred.to_csv(out/'session_holdout_predictions.csv',index=False)
    print('\nFINAL TRAINING ON ALL 390 RECORDINGS',flush=True)
    model=build(X,args.seed)
    h=model.fit(X,y,epochs=args.epochs,batch_size=16,verbose=0)
    pd.DataFrame(h.history).to_csv(out/'final_training_history.csv',index=False)
    model.save(out/'letters_vertical_cnn.keras')
    all_y=[]; all_p=[]; all_rf=[]; comparison=[]
    for i,(stamp,d,z,t,rf) in enumerate(tests,1):
        prob=model.predict(z,verbose=0); p=prob.argmax(1)
        summary.append(report(f'cnn_replay_{i}',t,p,out))
        rp=np.array([LETTERS.index(v) for v in rf]); summary.append(report(f'rf_recorded_{i}',t,rp,out))
        pred=prediction_frame(d,p,prob); pred['rf_prediction']=rf; pred['rf_correct']=rp==t; pred['session']=stamp
        comparison.append(pred); all_y.extend(t); all_p.extend(p); all_rf.extend(rp)
    t=np.array(all_y); p=np.array(all_p); r=np.array(all_rf)
    summary.append(report('cnn_replay_combined',t,p,out)); summary.append(report('rf_recorded_combined',t,r,out))
    pd.concat(comparison,ignore_index=True).to_csv(out/'paired_replay_predictions.csv',index=False)
    print('\nPAIRED REPLAY: CNN only correct:',int(((p==t)&(r!=t)).sum()),'RF only correct:',int(((r==t)&(p!=t)).sum()))
    table=pd.DataFrame(summary); table.to_csv(out/'metrics.csv',index=False)
    print('\nFINAL COMPARISON\n',table.to_string(index=False))
    print('\nSaved outputs:',out,'\nOriginal datasets and Random Forest model not modified.')

if __name__=='__main__':
    main()
