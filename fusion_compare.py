#!/usr/bin/env python3
"""
Two-model fusion + model comparison (Card B3 / Annex D0 / item F).
Fusion pair (Annex D0): profile CNN + image model (cap50 no-attention reference).
One global weight w in {0,0.25,0.5,0.75,1} selected on VALIDATION macro-F1 (ties:
closest to 0.5). No extra fit. All four systems compared on the SAME validation
split (test frozen until results freeze 13 Nov 2026).

Outputs (results/):
  model_comparison.csv
  fusion_val_predictions.npz
"""
import json, csv
from pathlib import Path
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             precision_score, precision_recall_fscore_support,
                             confusion_matrix)

HERE = Path(__file__).resolve().parent
OUTDIR = HERE / "results"

def loadp(name):
    d = np.load(OUTDIR / name, allow_pickle=True)
    return d

img  = loadp("reference_val_predictions.npz")     # image (cap50 no-attention ref)
prof = loadp("profile_cnn_val_predictions.npz")  # profile CNN
rf   = loadp("hsv_lbp_val_predictions.npz")      # HSV+LBP RF

P_img  = img["probs"].astype(np.float64)
P_prof = prof["probs"].astype(np.float64)
P_rf   = rf["probs"].astype(np.float64)
y_img  = img["labels"].astype(int)
y_prof = prof["labels"].astype(int)
y_rf   = rf["labels"].astype(int)

# align by labels (same deterministic load_split order); sanity-check identity
assert np.array_equal(y_img, y_prof), "image/profile val labels misaligned"
assert np.array_equal(y_img, y_rf), "image/RF val labels misaligned"
y = y_img
nC = P_img.shape[1]
classes = [str(c) for c in img["classes"]]

def metrics_from_probs(P):
    pred = P.argmax(1)
    return {
        "val_accuracy": round(float(accuracy_score(y, pred)), 4),
        "val_macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        "val_macro_recall": round(float(recall_score(y, pred, average="macro", zero_division=0)), 4),
        "val_macro_precision": round(float(precision_score(y, pred, average="macro", zero_division=0)), 4),
    }

def metrics_from_pred(pred):
    return {
        "val_accuracy": round(float(accuracy_score(y, pred)), 4),
        "val_macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        "val_macro_recall": round(float(recall_score(y, pred, average="macro", zero_division=0)), 4),
        "val_macro_precision": round(float(precision_score(y, pred, average="macro", zero_division=0)), 4),
    }

# ---- fusion weight selection on validation macro-F1 (D0 rule) ----
ws = [0.0, 0.25, 0.5, 0.75, 1.0]
fusion_results = {}
best_w, best_f1 = None, -1.0
for w in ws:
    fused = w * P_prof + (1.0 - w) * P_img
    m = metrics_from_probs(fused)
    fusion_results[str(w)] = m
    if m["val_macro_f1"] > best_f1 + 1e-9:
        best_f1 = m["val_macro_f1"]; best_w = w
# ties -> closest to 0.5
tied = [w for w in ws if abs(fusion_results[str(w)]["val_macro_f1"] - best_f1) < 1e-9]
if len(tied) > 1:
    best_w = min(tied, key=lambda w: abs(w - 0.5))
P_fused = best_w * P_prof + (1.0 - best_w) * P_img
fused_m = metrics_from_probs(P_fused)

np.savez_compressed(OUTDIR / "fusion_val_predictions.npz",
                    probs=P_fused, labels=y, weight=best_w,
                    classes=np.array(classes, dtype=object))

# ---- comparison table ----
img_m  = metrics_from_probs(P_img)
prof_m = metrics_from_probs(P_prof)
rf_m   = metrics_from_pred(rf["preds"].astype(int))   # RF: hard preds from baseline

rows = [
    ("image_model_reference_cap50", img_m, ""),
    ("profile_cnn_cap50", prof_m, ""),
    ("hsv_lbp_rf_baseline_cap50", rf_m, ""),
    ("fusion_profile+image_cap50", fused_m, str(best_w)),
]
with open(OUTDIR / "model_comparison.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "val_accuracy", "val_macro_f1", "val_macro_recall",
                "val_macro_precision", "fusion_weight", "n_val"])
    for name, m, fw in rows:
        w.writerow([name, m["val_accuracy"], m["val_macro_f1"],
                    m["val_macro_recall"], m["val_macro_precision"], fw, len(y)])

print("=== MODEL COMPARISON (validation, cap50) ===")
print(f"{'model':32s} {'acc':>6} {'macF1':>6} {'macRec':>6} {'macPrec':>6} {'w':>5}")
for name, m, fw in rows:
    print(f"{name:32s} {m['val_accuracy']:>6} {m['val_macro_f1']:>6} "
          f"{m['val_macro_recall']:>6} {m['val_macro_precision']:>6} {fw:>5}")
print(f"\nselected fusion weight (val macro-F1, ties->0.5): {best_w}")
print("fusion weights tried:")
for k,v in fusion_results.items():
    print(f"  w={k}: macF1={v['val_macro_f1']}")
print("wrote results/model_comparison.csv, results/fusion_val_predictions.npz")
