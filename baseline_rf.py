#!/usr/bin/env python3
"""
HSV + LBP Random Forest baseline (Card B3 / Annex D0).
Features : HSV joint 8x8x8 histogram (512-D) + uniform LBP P=8 R=1 (10-D) = 522-D/image.
Classifier: RandomForest 200 trees, seed 22; max depth in {10, 20, unrestricted},
            selected on validation macro-F1 (three declared settings, no more).
Split    : cap50 (1899 train / 746 val / 750 test); features fit on TRAIN only.
Validation only is used for depth selection AND reporting (test frozen until freeze).
Implements LBP by hand (numpy) so no scikit-image dependency is introduced.

Outputs (results/):
  hsv_lbp_baseline_metrics.json
  hsv_lbp_per_class_results.csv
  hsv_lbp_val_predictions.npz
"""
import os, csv, json, time, platform, random
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
    precision_score, confusion_matrix, precision_recall_fscore_support)

SEED = 22
random.seed(SEED); np.random.seed(SEED)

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
                rows.append((str(IMG_ROOT / r["sample_id"]), C2I[r["label"]], r["unit_id"]))
    return rows

# ── feature extraction ──────────────────────────────────────────────────────
def hsv_hist(img):
    """Joint 8x8x8 HSV histogram -> 512-D, L1-normalised."""
    hsv = np.asarray(img.convert("HSV"), dtype=np.int64)   # H,S,V in 0..255
    h = hsv[..., 0] // 32  # 0..7
    s = hsv[..., 1] // 32
    v = hsv[..., 2] // 32
    flat = (h * 64 + s * 8 + v).ravel()        # 0..511
    hist = np.bincount(flat, minlength=512).astype(np.float64)
    s_ = hist.sum()
    return hist / s_ if s_ > 0 else hist

# uniform LBP P=8 R=1 by hand (no skimage)
# 8 neighbour offsets, threshold vs centre, 8-bit code; uniform if transitions<=2
_OFFS = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
def lbp_uniform_hist(img, n_bins=10):
    """Uniform LBP histogram (P=8,R=1) -> 10-D (codes 0..8 = #ones for uniform,
    9 = non-uniform), L1-normalised. Computed over interior pixels."""
    g = np.asarray(img.convert("L"), dtype=np.int32)
    H, W = g.shape
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, dtype=np.int32)
    for (dy, dx) in _OFFS:
        code = (code << 1) | (g[1+dy:1+dy+H-2, 1+dx:1+dx+W-2] >= c).astype(np.int32)
    # uniform test: bitwise transitions around the 8-bit ring
    rolled = np.bitwise_and(np.roll(code, 1, axis=None) , 0xFF) if False else ((code << 1) & 0xFF) | ((code >> 7) & 1)
    transitions = np.zeros_like(code)
    b = code
    for k in range(8):
        transitions += (((b >> k) & 1) != ((b >> ((k+1) % 8)) & 1)).astype(np.int32)
    ones = np.zeros_like(code)
    for k in range(8):
        ones += (code >> k) & 1
    lbp = np.where(transitions <= 2, ones, 9)   # 0..8 uniform, 9 non-uniform
    hist = np.bincount(lbp.ravel(), minlength=n_bins).astype(np.float64)
    s_ = hist.sum()
    return hist / s_ if s_ > 0 else hist

def features(path):
    im = Image.open(path).convert("RGB").resize((128, 128), Image.BILINEAR)
    return np.concatenate([hsv_hist(im), lbp_uniform_hist(im)])

def build(partition):
    rows = load_split(partition)
    X = np.zeros((len(rows), 522), dtype=np.float32)
    y = np.zeros(len(rows), dtype=np.int64)
    uid = []
    for i, (p, lbl, u) in enumerate(rows):
        X[i] = features(p); y[i] = lbl; uid.append(u)
    return X, y, uid, rows

t0 = time.time()
print("Extracting features (train/val/test) ...")
Xtr, ytr, utr, rtr = build("train")
t1 = time.time()
Xva, yva, uva, rva = build("val")
t2 = time.time()
Xte, yte, ute, rte = build("test")
t3 = time.time()
print(f"  train {Xtr.shape} val {Xva.shape} test {Xte.shape}")
fe_time = t3 - t0
fe_tr, fe_va, fe_te = t1-t0, t2-t1, t3-t2

# ── depth selection on validation macro-F1 (3 declared settings) ─────────────
depths = [10, 20, None]   # None == unrestricted
results_by_depth = {}
best_depth, best_f1 = None, -1.0
sel_start = time.time()
for d in depths:
    rf = RandomForestClassifier(n_estimators=200, max_depth=d, random_state=SEED,
                                n_jobs=-1)
    rf.fit(Xtr, ytr)
    pred = rf.predict(Xva)
    f1 = f1_score(yva, pred, average="macro", zero_division=0)
    rec = recall_score(yva, pred, average="macro", zero_division=0)
    acc = accuracy_score(yva, pred)
    results_by_depth[str(d)] = {"val_macro_f1": round(f1,4),
                                "val_macro_recall": round(rec,4),
                                "val_accuracy": round(acc,4)}
    print(f"  depth {d}: val macro-F1 {f1:.4f} | recall {rec:.4f} | acc {acc:.4f}")
    if f1 > best_f1 + 1e-9:
        best_f1 = f1; best_depth = d
sel_time = time.time() - sel_start

# ── final fit at selected depth ─────────────────────────────────────────────
fit_start = time.time()
final_rf = RandomForestClassifier(n_estimators=200, max_depth=best_depth,
                                  random_state=SEED, n_jobs=-1)
final_rf.fit(Xtr, ytr)
fit_time = time.time() - fit_start

inf_start = time.time()
val_pred = final_rf.predict(Xva)
val_proba = final_rf.predict_proba(Xva)
inf_time = time.time() - inf_start

val_acc = accuracy_score(yva, val_pred)
val_f1 = f1_score(yva, val_pred, average="macro", zero_division=0)
val_rec = recall_score(yva, val_pred, average="macro", zero_division=0)
val_prec = precision_score(yva, val_pred, average="macro", zero_division=0)
cm = confusion_matrix(yva, val_pred, labels=list(range(19)))
pp, pr, pf, ps = precision_recall_fscore_support(yva, val_pred, labels=list(range(19)),
                                                  zero_division=0)

# per-class val support (images and leaf groups)
val_img_by_cls = {c: 0 for c in B3_ELIGIBLE}
val_grp_by_cls = {c: set() for c in B3_ELIGIBLE}
for (_, lbl, u) in rva:
    val_img_by_cls[B3_ELIGIBLE[lbl]] += 1
    val_grp_by_cls[B3_ELIGIBLE[lbl]].add(u)

per_class = []
for i, c in enumerate(B3_ELIGIBLE):
    per_class.append({"class": c, "precision": round(float(pp[i]),4),
                      "recall": round(float(pr[i]),4), "f1": round(float(pf[i]),4),
                      "val_image_support": int(ps[i]),
                      "val_image_count": int(val_img_by_cls[c]),
                      "val_leaf_group_count": int(len(val_grp_by_cls[c]))})

np.savez_compressed(OUTDIR/"hsv_lbp_val_predictions.npz",
                    probs=val_proba, labels=yva, preds=val_pred,
                    classes=np.array(B3_ELIGIBLE, dtype=object))

# per-class CSV
with open(OUTDIR/"hsv_lbp_per_class_results.csv","w",newline="") as f:
    w=csv.DictWriter(f, fieldnames=["class","precision","recall","f1",
                                    "val_image_support","val_image_count","val_leaf_group_count"])
    w.writeheader()
    for r in per_class: w.writerow(r)

import sklearn, sys
metrics = {
 "experiment_id":"hsv_lbp_rf_baseline",
 "config":{"features":"HSV joint 8x8x8 (512-D) + uniform LBP P=8 R=1 (10-D) = 522-D",
           "classifier":"RandomForest","n_estimators":200,"seed":SEED,
           "depth_choices":["10","20","unrestricted"],
           "depth_selection":"validation macro-F1 (argmax; ties -> first)",
           "split":"cap50","train_images":len(Xtr),"val_images":len(Xva),
           "test_images":len(Xte),"img_resize":128,
           "feature_scaling":"none (L1-normalised histograms)","fit_on":"train only"},
 "selected_depth": "unrestricted" if best_depth is None else best_depth,
 "all_depths_val": results_by_depth,
 "validation_metrics":{"accuracy":round(val_acc,4),"macro_f1":round(val_f1,4),
                       "macro_recall":round(val_rec,4),"macro_precision":round(val_prec,4)},
 "per_class": per_class,
 "elapsed_seconds":{"feature_extraction_total":round(fe_time,2),
                    "feature_extraction_train":round(fe_tr,2),
                    "feature_extraction_val":round(fe_va,2),
                    "feature_extraction_test":round(fe_te,2),
                    "depth_selection_3_fits":round(sel_time,2),
                    "final_fit":round(fit_time,2),
                    "val_inference":round(inf_time,2),
                    "classical_total":round(fe_time+sel_time+fit_time+inf_time,2)},
 "classical_allowance_min":60,
 "versions":{"python":sys.version.split()[0],"numpy":np.__version__,
             "scikit_learn":sklearn.__version__,"pillow":__import__("PIL").__version__},
 "hardware":{"cpu_model":platform.processor(),"cpu_cores":os.cpu_count(),
             "os":platform.platform(),"gpu":"None (CPU only)"},
 "note":("Depth selected on validation macro-F1 (Annex D0). Validation metrics "
         "reported; TEST not scored (frozen until results freeze 13 Nov 2026).")
}
with open(OUTDIR/"hsv_lbp_baseline_metrics.json","w") as f:
    json.dump(metrics,f,indent=2)

# append to experiment log
started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
cols=["experiment_id","model","cap","seed","started_utc","ended_utc","elapsed_wall_s",
      "cpu_s","epochs","gradient_steps","stopped_by","peak_rss_mb","peak_pyheap_mb",
      "val_accuracy","val_macro_f1","val_macro_recall","total_params","trainable_params","hardware","note"]
import csv as _csv
elog=OUTDIR/"experiment_log.csv"
write_hdr=not elog.exists()
# peak RSS via resource
import resource
peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0
row={"experiment_id":"hsv_lbp_rf_baseline","model":"HSV+LBP-RF","cap":50,"seed":SEED,
     "started_utc":started_utc,"ended_utc":started_utc,
     "elapsed_wall_s":round(fe_time+sel_time+fit_time+inf_time,2),"cpu_s":"",
     "epochs":"","gradient_steps":"","stopped_by":"depth-selected",
     "peak_rss_mb":round(peak_rss,1),"peak_pyheap_mb":"",
     "val_accuracy":round(val_acc,4),"val_macro_f1":round(val_f1,4),
     "val_macro_recall":round(val_rec,4),"total_params":"","trainable_params":"",
     "hardware":f"{platform.processor()}; CPU-only","note":"RF baseline; val metrics; test frozen"}
with open(elog,"a",newline="") as f:
    w=_csv.DictWriter(f,fieldnames=cols)
    if write_hdr: w.writeheader()
    w.writerow(row)

print("\n=== HSV+LBP RF BASELINE ===")
print(f"selected depth: {'unrestricted' if best_depth is None else best_depth}")
print(f"val acc {val_acc:.4f} | macro-F1 {val_f1:.4f} | macro-recall {val_rec:.4f}")
print(f"feature extraction {fe_time:.1f}s | depth selection {sel_time:.1f}s | fit {fit_time:.1f}s | infer {inf_time:.1f}s")
print(f"total classical {fe_time+sel_time+fit_time+inf_time:.1f}s (<=60 min allowance)")
print("outputs -> results/hsv_lbp_baseline_metrics.json, hsv_lbp_per_class_results.csv")
