"""Run from AirGesture-Recognition with numpy, pandas and matplotlib. Offline only."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

base = Path("results/continuous_50ms")
archive = base / "independent_validation_v1/20261226_161508_107653"
meta = json.loads((archive / "manifest.json").read_text())
saved = pd.read_csv(archive / "segments.csv")
out = base / "gesture_boundaries_v1" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
out.mkdir(parents=True)
gaps = []
navy, teal, red, blue, amber = "#15304a", "#087e78", "#b83934", "#3965ac", "#a45609"

def smooth(x):
    return pd.Series(x).rolling(5, min_periods=1).mean().to_numpy()

def groups(hit):
    ids = np.flatnonzero(hit)
    return [(q[0], q[-1]) for q in np.split(ids, np.where(np.diff(ids) > 23)[0]+1)
            if len(q) >= 5 and q[-1]-q[0]+1 >= 28]

def quiet(hit):
    return int(max(np.diff(np.flatnonzero(np.r_[True, hit, True]))-1))

for run, target in meta["runs"].items():
    name = run.split("/")[0]
    folder = Path("data/continuous_50ms_annotated_v1") / run
    for p in [folder/"stream.csv", folder/"annotations.csv"]:
        if hashlib.sha256(p.read_bytes()).hexdigest() != meta["source_hashes"][p.as_posix()]:
            raise ValueError(f"Input hash mismatch for {p}")
    df = pd.read_csv(folder/"stream.csv")
    ann = pd.read_csv(folder/"annotations.csv")
    t = df.host_seconds.to_numpy()
    x = df["ax ay az gx gy gz".split()].to_numpy()
    mag = np.linalg.norm(x[:, :3], axis=1)
    a = smooth(abs(mag-np.median(mag)))
    g = smooth(np.linalg.norm(x[:, 3:],axis=1))
    A, G = a >= .25, g >= .30
    det = groups(A | G)
    d = saved[saved.session == name]
    if len(d) != len(det) or not np.allclose(t[np.array(det)], d[["start","end"]], rtol=0, atol=1e-7):
        raise ValueError(f"Segmentation mismatch for {name}")
    s, e = ann.start_host_seconds.to_numpy(), ann.end_host_seconds.to_numpy()
    overlap = np.minimum(d.end.to_numpy()[:,None],e)-np.maximum(d.start.to_numpy()[:,None],s)
    merges = overlap >= .5
    print(name, "merged pairs", ['+'.join(np.array(list(target))[row]) for row in merges if row.sum()>1])
    for k in range(9):
        mask = (t>e[k]) & (t<s[k+1])
        gaps.append(dict(session=name, pair=target[k]+" to "+target[k+1],
                         merged=bool((merges[:,k]&merges[:,k+1]).any()),
                         pause_seconds=round(s[k+1]-e[k],3), samples=int(mask.sum()),
                         accel_hits=int(A[mask].sum()),gyro_hits=int(G[mask].sum()),
                         longest_quiet_samples=quiet((A|G)[mask]),
                         quiet_without_gyro=quiet(A[mask]),quiet_without_accel=quiet(G[mask])))
    fig, axes = plt.subplots(3,1,figsize=(16,8),sharex=True,gridspec_kw={'height_ratios':[1,1,1.1]})
    fig.subplots_adjust(left=.110,right=.974,top=.82,bottom=.14,hspace=.16)
    fig.text(.110,.93,f"{name}    /    Gesture boundaries",fontsize=22,color=navy,weight='bold')
    fig.text(.110,.874,f"Target   {target}      •      Original output   {''.join(d.original.astype(str))}      •      {len(d)} detections      •      {int((merges.sum(1)>1).sum())} merged      •      {int(d.extra.sum())} extra",fontsize=13,color=navy)
    fig.legend(handles=[Patch(color=c,label=l) for c,l in [(teal,'Single'),(red,'Merged'),(amber,'Extra')]],loc='upper right',bbox_to_anchor=(.98,.955),ncol=3,frameon=False)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.set_xlim(0,100)
        ax.set_xticks(range(0,101,5))
        ax.tick_params(length=0,pad=7,colors=navy)
        ax.grid(axis='x',color='#dce4ee',lw=.7)
        ax.set_axisbelow(True)
    for ax,y,th,col,lab in zip(axes[:2],[a,g],[.25,.30],[blue,teal],["Acceleration\ndeviation\n(m/s²)","Angular speed\n(rad/s)"]):
        for l,r in zip(s,e):
            ax.axvspan(l,r,color='#e6edf5',alpha=.74,lw=0)
        ax.plot(t,y,color=col,lw=1.25)
        ax.axhline(th,color=red,ls='--',lw=1)
        ax.set_ylim(0,max(y)*1.08)
        ax.set_ylabel(lab,rotation=0,labelpad=37,va='center',color=navy)
    ax=axes[2]
    ax.set_ylim(-.5,2.5)
    ax.set_yticks([2,1,0],["Manual","Detected","4 s window"])
    def bar(l,r,y,c,label):
        ax.barh(y,r-l,left=l,height=.72,color=c)
        ax.text((l+r)/2,y,label,ha='center',va='center',color='white',weight='bold',fontsize=11)
    for l,r,z in zip(s,e,target):
        bar(l,r,2,navy,z)
    for row,m in zip(d.itertuples(),merges):
        bar(row.start,row.end,1,amber if row.extra else red if m.sum()>1 else teal,str(row.original))
        bar(row.window_start,row.window_end,0,blue,'')
    ax.set_xlabel("Elapsed host time (seconds)",labelpad=8,color=navy)
    fig.text(.110,.026,"Shading marks manual gestures. Dashed lines mark thresholds (0.25 m/s² and 0.30 rad/s). Either signal can trigger activity. A split requires 23 consecutive inactive samples.",color=navy,fontsize=10)
    fig.savefig(out/(name+".png"),dpi=150)
    plt.close(fig)
report = pd.DataFrame(gaps)
report.to_csv(out/"pauses.csv",index=False)
print(report[report.merged].to_string(index=False))
print("Saved",out)
