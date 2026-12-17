# Generates the English charts in docs/images/ from results/ (run from the project root: python docs/make_charts.py . docs/images)
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
base, out = sys.argv[1], sys.argv[2]
C = ["BYE","GOOD","HAPPY","HELLO","HELP","HOMEWORK","MORNING","VANILLA"]
col = {"RNN":"#4C72B0","LSTM":"#DD8452","GRU":"#55A868"}
res = {m: pd.read_csv(f"{base}/results/{p}_resultados.csv") for m,p in [("RNN","02_RNN"),("LSTM","03_LSTM"),("GRU","04_GRU")]}
npz = {m: np.load(f"{base}/results/{p}_test_probs.npz", allow_pickle=True) for m,p in [("RNN","02_RNN"),("LSTM","03_LSTM"),("GRU","04_GRU")]}
y = npz["LSTM"]["y"]

# 1. LSTM per-seed metrics
r = res["LSTM"]; x = np.arange(len(r)); w = .2
fig, ax = plt.subplots(figsize=(11,4.8))
for i,(c,lab,cl) in enumerate([("val_accuracy","Validation accuracy","#999999"),("test_accuracy","Test accuracy","#DD8452"),
                                ("test_cobertura","Test coverage (τ=0.70)","#8172B3"),("test_acc_efectiva","Test effective accuracy","#C44E52")]):
    ax.bar(x+(i-1.5)*w, r[c], w, label=lab, color=cl)
ax.set_xticks(x, [f"seed {s}\n({e} ep.)" for s,e in zip(r.semilla, r.epocas)], fontsize=8)
ax.set_ylim(.5,1.02); ax.grid(axis="y",alpha=.3); ax.legend(ncol=4,fontsize=8,loc="upper center",bbox_to_anchor=(0.5,-0.16),frameon=False)
ax.set_title("LSTM: metrics for each of the 10 seeds (seed 1 deployed, chosen on validation)")
plt.tight_layout(); plt.savefig(f"{out}/lstm_seed_metrics.png",dpi=130); plt.close()

# 2. Coverage / accuracy vs threshold, LSTM seeds vs RNN & GRU mean
th = np.linspace(.3,.99,60)
fig, axes = plt.subplots(1,2,figsize=(11,4))
for m in ["RNN","LSTM","GRU"]:
    P = npz[m]["probs"]
    cov = np.array([[ (p.max(1)>=t).mean() for t in th] for p in P])
    eff = np.array([[ ((p.argmax(1)==y)&(p.max(1)>=t)).mean() for t in th] for p in P])
    if m=="LSTM":
        for k in range(len(P)):
            axes[0].plot(th,cov[k],color=col[m],alpha=.25,lw=1); axes[1].plot(th,eff[k],color=col[m],alpha=.25,lw=1)
    axes[0].plot(th,cov.mean(0),color=col[m],lw=2.2,label=f"{m} (mean of 10 seeds)")
    axes[1].plot(th,eff.mean(0),color=col[m],lw=2.2,label=f"{m} (mean of 10 seeds)")
for a,t in zip(axes,["Coverage vs. threshold","Effective accuracy vs. threshold"]):
    a.axvline(.7,color="k",ls="--",lw=1); a.set_xlabel("confidence threshold τ"); a.set_title(t); a.grid(alpha=.3); a.legend(fontsize=8)
fig.suptitle("Thin orange lines: individual LSTM seeds — the LSTM is the least confident and most variable model",fontsize=10)
plt.tight_layout(); plt.savefig(f"{out}/lstm_threshold_curves.png",dpi=130); plt.close()

# 3. LSTM confusion matrix, deployed seed 1 and 10-seed ensemble
fig, axes = plt.subplots(1,2,figsize=(13,5.6))
for a,(p,t) in zip(axes,[(npz["LSTM"]["probs"][1],"LSTM deployed seed 1 (accuracy 0.79)"),(npz["LSTM"]["probs"].mean(0),"LSTM 10-seed ensemble (accuracy 0.84)")]):
    pred = np.where(p.max(1)>=.7, p.argmax(1), 8)
    cm = confusion_matrix(y,pred,labels=range(9))[:8]
    a.imshow(cm,cmap="Oranges")
    for i in range(8):
        for j in range(9):
            if cm[i,j]: a.text(j,i,cm[i,j],ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    a.set_xticks(range(9),C+["Unclass."],rotation=45,ha="right"); a.set_yticks(range(8),C)
    a.set_xlabel("prediction (threshold 0.70)"); a.set_title(t)
axes[0].set_ylabel("true class")
plt.tight_layout(); plt.savefig(f"{out}/lstm_confusion.png",dpi=130); plt.close()

# 4. Test accuracy per seed, three models
fig, ax = plt.subplots(figsize=(8,3.8))
for m in ["RNN","LSTM","GRU"]:
    ax.plot(res[m].semilla,res[m].test_accuracy,"o-",color=col[m],label=f"{m} (mean {res[m].test_accuracy.mean():.3f})",lw=2.5 if m=="LSTM" else 1.2)
ax.set_xlabel("seed"); ax.set_ylabel("test accuracy"); ax.set_xticks(range(10)); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title("Test accuracy by seed (paired seeds across models)")
plt.tight_layout(); plt.savefig(f"{out}/test_accuracy_by_seed.png",dpi=130); plt.close()
print("ok")
