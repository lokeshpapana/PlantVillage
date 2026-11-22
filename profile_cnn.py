#!/usr/bin/env python3
"""
1-D colour/texture profile CNN (Card B3 / Annex D0 / Handout §4).

Representation (physically justified cross-section, not an arbitrary re-encoding):
  per-channel mean-intensity profile along the horizontal axis.
  image 128x128 RGB -> per channel, mean over rows -> 128-length vector per channel;
  3 channels concatenated/stacked -> a (3,128) 1-D signal = "384-pt profile".

Model: 3x Conv1d-ReLU-MaxPool -> Linear(19). <=250,000 trainable params.
Train  : cap50 (1899/746/750), seed 22, <=30 epochs or <=30 min, early stop 5.
Eval   : VALIDATION only (test frozen until freeze 13 Nov 2026).

Outputs (results/):
  profile_cnn_metrics.json
  profile_cnn_per_class_results.csv
  profile_cnn_confusion_matrix.png
  profile_cnn_val_predictions.npz
  (appends row 'profile_cnn' to experiment_log.csv)
"""
import os, csv, json, time, random, platform, resource, tracemalloc
from pathlib import Path
import numpy as np
from PIL import Image

SEED = 22
random.seed(SEED); np.random.seed(SEED)
import torch
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

HERE     = Path(__file__).resolve().parent
CAP_CSV  = HERE / "Team15_B3_Week1_Week2_Submission" / "T15_B3_cap50.csv"
IMG_ROOT = HERE / "PlantVillage-Dataset"
OUTDIR   = HERE / "results"; OUTDIR.mkdir(exist_ok=True)

B3_ELIGIBLE = [
    "Apple___Apple_scab","Apple___healthy","Blueberry___healthy",
    "Cherry_(including_sour)___healthy","Grape___Black_rot",
    "Grape___Esca_(Black_Measles)","Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Orange___Haunglongbing_(Citrus_greening)","Peach___Bacterial_spot",
    "Pepper,_bell___Bacterial_spot","Pepper,_bell___healthy",
    "Potato___Early_blight","Potato___Late_blight","Soybean___healthy",
    "Strawberry___healthy","Tomato___Bacterial_spot","Tomato___Early_blight",
    "Tomato___Leaf_Mold","Tomato___Spider_mites Two-spotted_spider_mite",
]
C2I = {c: i for i, c in enumerate(B3_ELIGIBLE)}

def load_split(partition):
    rows = []
    with open(CAP_CSV) as f:
        for r in csv.DictReader(f):
            if r["partition"] == partition and r["label"] in C2I:
                rows.append((str(IMG_ROOT / r["sample_id"]), C2I[r["label"]], r["sample_id"]))
    return rows

L = 128  # profile length per channel
def profile(path):
    im = Image.open(path).convert("RGB").resize((L, L), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)          # (L,L,3)
    prof = a.mean(axis=1)                           # mean over rows -> (L,3)
    return prof.T.astype(np.float32)               # (3, L)

class ProfileDS(Dataset):
    def __init__(self, items, mean, std):
        self.items=items; self.mean=mean; self.std=std
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        p,lbl,_ = self.items[i]
        x = profile(p)                              # (3,L)
        x = (x - self.mean) / self.std
        return torch.from_numpy(x), lbl

print("Loading split ...")
tr = load_split("train"); va = load_split("val"); te = load_split("test")
print(f"  train {len(tr)} val {len(va)} test {len(te)}")
assert len(tr)==1899 and len(va)==746 and len(te)==750

# normalisation stats from TRAIN only
Xtr = np.stack([profile(p) for p,_,_ in tr])      # (N,3,L)
mean = Xtr.mean(axis=(0,2)).reshape(3,1).astype(np.float32)
std  = Xtr.std(axis=(0,2)).reshape(3,1).astype(np.float32)+1e-6

class ProfileCNN(nn.Module):
    def __init__(self, n_classes=19):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3,64,5,padding=2), nn.ReLU(), nn.MaxPool1d(2),   # L/2
            nn.Conv1d(64,128,5,padding=2), nn.ReLU(), nn.MaxPool1d(2),# L/4
            nn.Conv1d(128,128,3,padding=1), nn.ReLU(), nn.MaxPool1d(2),# L/8
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(128*(L//8), n_classes))
    def forward(self,x): return self.head(self.net(x))

device=torch.device("cpu")
model=ProfileCNN(19).to(device)
total_p=sum(p.numel() for p in model.parameters())
train_p=sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"ProfileCNN params: total {total_p:,} | trainable {train_p:,} (cap 250,000)")
assert train_p <= 250000, "exceeds Annex D0 from-scratch param cap"

BATCH=32
train_loader=DataLoader(ProfileDS(tr,mean,std),batch_size=BATCH,shuffle=True,
                        num_workers=0,generator=torch.Generator().manual_seed(SEED))
val_loader=DataLoader(ProfileDS(va,mean,std),batch_size=BATCH,shuffle=False,num_workers=0)
test_loader=DataLoader(ProfileDS(te,mean,std),batch_size=BATCH,shuffle=False,num_workers=0)
crit=nn.CrossEntropyLoss()
opt=torch.optim.Adam(model.parameters(),lr=1e-3)

tracemalloc.start()
cpu0=time.process_time(); wall0=time.monotonic()
best=float("inf"); noimp=0; logs=[]; steps=0; stop=None; ckpt=OUTDIR/"profile_cnn_best_ckpt.pt"
print(f"Training: <=30 epochs / <=30 min, seed {SEED}")
for ep in range(1,31):
    if time.monotonic()-wall0>=1800: stop="30-min clock"; break
    model.train(); tl=0; n=0
    for xb,yb in train_loader:
        xb,yb=xb.to(device),yb.to(device)
        opt.zero_grad(); out=model(xb); loss=crit(out,yb); loss.backward(); opt.step()
        tl+=loss.item()*len(xb); n+=len(xb); steps+=1
        if time.monotonic()-wall0>=1800: stop="30-min clock"; break
    if stop: break
    tl/=max(n,1)
    model.eval(); vl=0; nv=0
    with torch.no_grad():
        for xb,yb in val_loader:
            xb,yb=xb.to(device),yb.to(device)
            vl+=crit(model(xb),yb).item()*len(xb); nv+=len(xb)
    vl/=max(nv,1)
    logs.append({"epoch":ep,"train_loss":round(tl,6),"val_loss":round(vl,6),
                 "epoch_seconds":round(time.monotonic()-wall0,2)})
    print(f"  ep {ep:2d} | tr {tl:.4f} | va {vl:.4f} | {time.monotonic()-wall0:.1f}s", flush=True)
    if vl < best-1e-6:
        best=vl; noimp=0; torch.save(model.state_dict(),ckpt)
    else:
        noimp+=1
        if noimp>=5: stop=f"early stopping (5 non-improving val checks, epoch {ep})"; break
    if ep==30: stop="30 epochs"
wall1=time.monotonic(); cpu1=time.process_time()
el=wall1-wall0; cp=cpu1-cpu0
_,pypeak=tracemalloc.get_traced_memory(); tracemalloc.stop()
pypeak_mb=pypeak/(1024**2)
peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0
if ckpt.exists(): model.load_state_dict(torch.load(ckpt,map_location=device))

# timed unscored test inference
model.eval(); ti=time.monotonic()
with torch.no_grad():
    for xb,_ in test_loader: _=model(xb.to(device))
infer_s=time.monotonic()-ti

# validation eval
model.eval(); probs=[]; lab=[]; ids=[]
with torch.no_grad():
    for xb,yb in val_loader:
        probs.append(model(xb.to(device)).softmax(1).cpu().numpy()); lab.append(yb.numpy())
for it in va: ids.append(it[2])
P=np.concatenate(probs,0); y=np.concatenate(lab,0); pr=P.argmax(1)
from sklearn.metrics import (accuracy_score,f1_score,recall_score,precision_score,
    confusion_matrix,precision_recall_fscore_support)
acc=accuracy_score(y,pr); f1=f1_score(y,pr,average="macro",zero_division=0)
rec=recall_score(y,pr,average="macro",zero_division=0); prec=precision_score(y,pr,average="macro",zero_division=0)
cm=confusion_matrix(y,pr,labels=list(range(19)))
pp,rr,ff,ss=precision_recall_fscore_support(y,pr,labels=list(range(19)),zero_division=0)
val_img={c:0 for c in B3_ELIGIBLE}; val_grp={c:set() for c in B3_ELIGIBLE}
for (_,l,u) in va:
    val_img[B3_ELIGIBLE[l]]+=1; val_grp[B3_ELIGIBLE[l]].add(u)
per=[]; mis={}
for i,c in enumerate(B3_ELIGIBLE):
    per.append({"class":c,"precision":round(float(pp[i]),4),"recall":round(float(rr[i]),4),
                "f1":round(float(ff[i]),4),"val_image_support":int(ss[i]),
                "val_image_count":int(val_img[c]),"val_leaf_group_count":int(len(val_grp[c]))})
    # misclassified example sample_ids (up to 5) for this true class
    mis_idx=np.where((y==i)&(pr!=i))[0]
    mis[c]=[ids[j] for j in mis_idx[:5]]
np.savez_compressed(OUTDIR/"profile_cnn_val_predictions.npz",probs=P,labels=y,
                    sample_ids=np.array(ids,dtype=object),classes=np.array(B3_ELIGIBLE,dtype=object))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(9,8)); im=ax.imshow(cm,cmap="Oranges")
ax.set_xticks(range(19)); ax.set_yticks(range(19))
ax.set_xticklabels(B3_ELIGIBLE,rotation=90,fontsize=6); ax.set_yticklabels(B3_ELIGIBLE,fontsize=6)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"Profile CNN (1-D mean-intensity, cap50) val confusion matrix\n"
             f"val macro-F1={f1:.3f} | acc={acc:.3f} | n=746 | params={train_p:,}")
for i in range(19):
    for j in range(19):
        v=cm[i,j]
        if v: ax.text(j,i,v,ha="center",va="center",fontsize=5,color="white" if v>cm.max()/2 else "black")
fig.colorbar(im,fraction=0.046,pad=0.04); fig.tight_layout()
fig.savefig(OUTDIR/"profile_cnn_confusion_matrix.png",dpi=150); plt.close(fig)

with open(OUTDIR/"profile_cnn_per_class_results.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["class","precision","recall","f1","val_image_support","val_image_count","val_leaf_group_count"])
    w.writeheader()
    for r in per: w.writerow(r)

import sys
M={"experiment_id":"profile_cnn",
 "config":{"model":"1-D profile CNN (Conv1d-ReLU-MaxPool x3 + Linear19)",
           "representation":"per-channel mean-intensity profile along horizontal axis (3,128) = 384-pt",
           "cap":50,"train_images":len(tr),"val_images":len(va),"test_images":len(te),
           "profile_length":L,"batch_size":BATCH,"lr":1e-3,"seed":SEED,
           "normalization":"per-channel mean/std from TRAIN only","optimizer":"Adam",
           "max_epochs":30,"wall_limit_min":30,"early_stop":5},
 "hardware":{"cpu_model":platform.processor(),"cpu_cores":os.cpu_count(),
             "os":platform.platform(),"gpu":"None (CPU only)",
             "torch_version":torch.__version__,"seed":SEED},
 "params":{"total":int(total_p),"trainable":int(train_p),"param_cap":250000},
 "training":{"elapsed_wall_seconds":round(el,3),"elapsed_wall_minutes":round(el/60,2),
             "cpu_time_seconds":round(cp,3),"epochs_completed":len(logs),
             "total_gradient_steps":steps,"stopped_by":stop,"best_val_loss":round(best,6)},
 "peak_memory_mb":{"peak_rss_main_process":round(peak_rss,1),"python_heap":round(pypeak_mb,1)},
 "inference_pass":{"n_test_images":len(te),"elapsed_seconds":round(infer_s,3),"labels_examined":False},
 "validation_metrics":{"accuracy":round(acc,4),"macro_f1":round(f1,4),
                       "macro_recall":round(rec,4),"macro_precision":round(prec,4)},
 "per_class":per,"misclassified_examples":mis,"epoch_logs":logs,
 "note":("1-D representation is a physically justified intensity cross-section along the "
         "horizontal axis (Handout §4), not an arbitrary re-encoding. Validation metrics only; "
         "test frozen until results freeze 13 Nov 2026.")}
with open(OUTDIR/"profile_cnn_metrics.json","w") as f: json.dump(M,f,indent=2)

cols=["experiment_id","model","cap","seed","started_utc","ended_utc","elapsed_wall_s","cpu_s",
 "epochs","gradient_steps","stopped_by","peak_rss_mb","peak_pyheap_mb","val_accuracy",
 "val_macro_f1","val_macro_recall","total_params","trainable_params","hardware","note"]
row={"experiment_id":"profile_cnn","model":"1D-profile-CNN","cap":50,"seed":SEED,
 "started_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
 "ended_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
 "elapsed_wall_s":round(el,3),"cpu_s":round(cp,3),"epochs":len(logs),"gradient_steps":steps,
 "stopped_by":stop,"peak_rss_mb":round(peak_rss,1),"peak_pyheap_mb":round(pypeak_mb,1),
 "val_accuracy":round(acc,4),"val_macro_f1":round(f1,4),"val_macro_recall":round(rec,4),
 "total_params":int(total_p),"trainable_params":int(train_p),
 "hardware":f"{platform.processor()}; CPU-only","note":"1D profile CNN; val metrics; test frozen"}
elog=OUTDIR/"experiment_log.csv"
wh=not elog.exists()
with open(elog,"a",newline="") as f:
    w=csv.DictWriter(f,fieldnames=cols)
    if wh: w.writeheader()
    w.writerow(row)

print("\n=== PROFILE CNN ===")
print(f"params {train_p:,} | elapsed {el:.1f}s | epochs {len(logs)} | stopped {stop}")
print(f"val acc {acc:.4f} | macro-F1 {f1:.4f} | macro-recall {rec:.4f}")
print(f"unscored test inference {infer_s:.3f}s | peak RSS {peak_rss:.1f} MB")
print("outputs -> results/profile_cnn_metrics.json, profile_cnn_per_class_results.csv, profile_cnn_confusion_matrix.png")
