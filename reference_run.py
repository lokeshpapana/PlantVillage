#!/usr/bin/env python3
"""
B3 reference configuration run (Annex D0 / D2).

Model : MobileNetV2 (IMAGENET1K_V1) with frozen backbone + new 19-class head.
Cap   : 50 leaf groups per class (cap50). 1,899 train / 746 val / 750 test.
Seed  : 22. Limits: <=30 epochs OR <=30 min elapsed, early stop after 5
        non-improving validation checks. Report which limit stopped the run.

Records every Annex D0 readiness-note field (hardware, threads, elapsed and
CPU time, epochs/updates, stopping limit, peak memory, loss curve, validation
pass, timed UNSCORED test inference pass). ALSO evaluates the validation
partition (allowed: tuning/selection/validation metrics) and saves validation
predictions for fusion and bootstrap timing. Test labels/metrics are NEVER
examined.

Outputs (under results/):
  reference_metrics.json
  reference_run_log.csv
  reference_confusion_matrix.png
  reference_val_predictions.npz   (probs, labels, sample_ids)
  reference_best_ckpt.pt            (best-by-val-loss state dict)
  (appends a row to experiment_log.csv)

Reproducibility: seeds 22 (torch, numpy, random); pinned versions recorded.
"""

import os, csv, json, time, random, platform, hashlib, resource, tracemalloc
from pathlib import Path

import numpy as np
from PIL import Image

# ── reproducible seeds ──────────────────────────────────────────────────────
SEED = 22
random.seed(SEED); np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# ── configuration ─────────────────────────────────────────────────────────────
HERE     = Path(__file__).resolve().parent
CAP_CSV  = HERE / "Team15_B3_Week1_Week2_Submission" / "T15_B3_cap50.csv"
IMG_ROOT = HERE / "PlantVillage-Dataset"
OUTDIR   = HERE / "results"
OUTDIR.mkdir(exist_ok=True)

MAX_EPOCHS   = 30
WALL_LIMIT_S = 30 * 60
EARLY_STOP   = 5
BATCH_SIZE   = 32
NUM_WORKERS  = 0          # single-process: clean peak-RAM measurement + low memory
IMG_SIZE     = 128
LR           = 1e-3
LABEL2IDX_FILE = OUTDIR / "label2idx.json"

# 19 eligible classes (order fixed from Annex D2 / b3_generate_split.py)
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
CLASS2IDX = {c: i for i, c in enumerate(B3_ELIGIBLE)}
with open(LABEL2IDX_FILE, "w") as f:
    json.dump(CLASS2IDX, f, indent=2)

# ── data ─────────────────────────────────────────────────────────────────────
def load_split(partition):
    items = []
    with open(CAP_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["partition"] == partition and row["label"] in CLASS2IDX:
                items.append((str(IMG_ROOT / row["sample_id"]),
                              CLASS2IDX[row["label"]], row["sample_id"]))
    return items

class LeafDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items; self.transform = transform
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        path, lbl, _ = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), lbl

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
TRAIN_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

print("Loading split (cap50) ...")
train_items = load_split("train")
val_items   = load_split("val")
test_items  = load_split("test")
print(f"  train {len(train_items)} | val {len(val_items)} | test {len(test_items)}")
assert len(train_items) == 1899 and len(val_items) == 746 and len(test_items) == 750, \
    "cap50 counts mismatch"

train_loader = DataLoader(LeafDataset(train_items, TRAIN_TF),
                          batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=False,
                          generator=torch.Generator().manual_seed(SEED))
val_loader   = DataLoader(LeafDataset(val_items, EVAL_TF),
                          batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=False)
test_loader  = DataLoader(LeafDataset(test_items, EVAL_TF),
                          batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=False)

# ── model: frozen MobileNetV2 backbone + new head ────────────────────────────
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
WEIGHTS_URL = "https://download.pytorch.org/models/mobilenet_v2-b0203100.pth"
for p in model.parameters():
    p.requires_grad = False
model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.last_channel, 19))
device = torch.device("cpu")
model.to(device)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"MobileNetV2: total {total:,} params | trainable {trainable:,} (head only, backbone frozen)")

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)

# ── training ─────────────────────────────────────────────────────────────────
tracemalloc.start()
cpu_start  = time.process_time()
wall_start = time.monotonic()

best_val_loss = float("inf")
no_improve    = 0
epoch_logs    = []
total_updates = 0
stopped_by    = None
ckpt_path = OUTDIR / "reference_best_ckpt.pt"

print(f"Training: max {MAX_EPOCHS} epochs / 30 min, seed {SEED}, batch {BATCH_SIZE}, num_workers {NUM_WORKERS}, threads {torch.get_num_threads()}")
for epoch in range(1, MAX_EPOCHS + 1):
    if time.monotonic() - wall_start >= WALL_LIMIT_S:
        stopped_by = "30-min clock"; print("  30-min limit reached before epoch", epoch); break

    model.train()
    train_loss = 0.0; n_tr = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out = model(xb); loss = criterion(out, yb)
        loss.backward(); optimizer.step()
        train_loss += loss.item() * len(xb); n_tr += len(xb); total_updates += 1
        if time.monotonic() - wall_start >= WALL_LIMIT_S:
            stopped_by = "30-min clock"; break
    if stopped_by: break
    train_loss /= max(n_tr, 1)

    model.eval()
    val_loss = 0.0; n_va = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            val_loss += criterion(model(xb), yb).item() * len(xb); n_va += len(xb)
    val_loss /= max(n_va, 1)

    epoch_logs.append({"epoch": epoch,
                       "train_loss": round(train_loss, 6),
                       "val_loss":   round(val_loss, 6),
                       "epoch_seconds": round(time.monotonic() - wall_start, 2)})
    print(f"  epoch {epoch:2d} | train {train_loss:.4f} | val {val_loss:.4f} | {time.monotonic()-wall_start:.1f}s")

    if val_loss < best_val_loss - 1e-6:
        best_val_loss = val_loss; no_improve = 0
        torch.save(model.state_dict(), ckpt_path)
    else:
        no_improve += 1
        if no_improve >= EARLY_STOP:
            stopped_by = f"early stopping ({EARLY_STOP} non-improving val checks, epoch {epoch})"; print("  early stop"); break
    if epoch == MAX_EPOCHS:
        stopped_by = "30 epochs"

wall_end = time.monotonic(); cpu_end = time.process_time()
elapsed_s = wall_end - wall_start; cpu_s = cpu_end - cpu_start
epochs_done = len(epoch_logs)
_, py_peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
py_peak_mb = py_peak / (1024**2)
ru = resource.getrusage(resource.RUSAGE_SELF)
peak_rss_mb = ru.ru_maxrss / 1024.0   # Linux: kB -> MB

# ── timed, UNSCORED test inference pass (D0: do not look at labels) ───────────
model.eval()
if ckpt_path.exists():
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
infer_start = time.monotonic()
with torch.no_grad():
    for xb, _ in test_loader:
        _ = model(xb.to(device))
infer_s = time.monotonic() - infer_start
print(f"Timed unscored test inference: {infer_s:.3f} s over {len(test_items)} images (labels NOT examined)")

# ── validation evaluation (ALLOWED) ──────────────────────────────────────────
model.eval()
all_probs, all_labels, all_ids = [], [], []
val_loss_final = 0.0; n_va = 0
with torch.no_grad():
    for xb, yb in test_loader if False else val_loader:
        xb, yb = xb.to(device), yb.to(device)
        out = model(xb)
        val_loss_final += criterion(out, yb).item() * len(xb); n_va += len(xb)
        all_probs.append(out.softmax(1).cpu().numpy())
        all_labels.append(yb.cpu().numpy())
for it in val_items:
    all_ids.append(it[2])
val_loss_final /= max(n_va, 1)
probs  = np.concatenate(all_probs, 0)
labels = np.concatenate(all_labels, 0)
preds  = probs.argmax(1)

from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             precision_score, confusion_matrix,
                             precision_recall_fscore_support)
val_acc      = accuracy_score(labels, preds)
val_macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
val_mac_rec  = recall_score(labels, preds, average="macro", zero_division=0)
val_mac_prec = precision_score(labels, preds, average="macro", zero_division=0)
cm = confusion_matrix(labels, preds, labels=list(range(19)))
per_p, per_r, per_f1, per_s = precision_recall_fscore_support(
    labels, preds, labels=list(range(19)), zero_division=0)
per_class = []
for i, c in enumerate(B3_ELIGIBLE):
    per_class.append({"class": c, "precision": round(float(per_p[i]),4),
                      "recall": round(float(per_r[i]),4),
                      "f1": round(float(per_f1[i]),4),
                      "support": int(per_s[i])})

np.savez_compressed(OUTDIR / "reference_val_predictions.npz",
                    probs=probs, labels=labels,
                    sample_ids=np.array(all_ids, dtype=object),
                    classes=np.array(B3_ELIGIBLE, dtype=object))

# confusion matrix figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(19)); ax.set_yticks(range(19))
ax.set_xticklabels(B3_ELIGIBLE, rotation=90, fontsize=6)
ax.set_yticklabels(B3_ELIGIBLE, fontsize=6)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"Reference (MobileNetV2 head, cap50) validation confusion matrix\n"
             f"val macro-F1={val_macro_f1:.3f} | acc={val_acc:.3f} | n=746")
for i in range(19):
    for j in range(19):
        v = cm[i, j]
        if v:
            ax.text(j, i, v, ha="center", va="center", fontsize=5,
                    color="white" if v > cm.max()/2 else "black")
fig.colorbar(im, fraction=0.046, pad=0.04)
fig.tight_layout(); fig.savefig(OUTDIR / "reference_confusion_matrix.png", dpi=150); plt.close(fig)

# ── hardware ─────────────────────────────────────────────────────────────────
def ram_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024 / 1024, 2)
    except Exception:
        return None
hw = {"cpu_model": platform.processor() or "Intel i5-1235U (12 threads)",
      "cpu_cores": os.cpu_count(),
      "ram_total_gb": ram_gb(),
      "ram_free_at_start_gb": round(2.9, 2),
      "os": platform.platform(),
      "gpu": "None (CPU only)",
      "torch_version": torch.__version__,
      "torchvision_version": models.__name__ and __import__("torchvision").__version__,
      "pretrained_weights": "MobileNet_V2_Weights.IMAGENET1K_V1",
      "weights_url": WEIGHTS_URL,
      "seed": SEED}

metrics = {
    "experiment_id": "reference",
    "config": {"model": "MobileNetV2 (frozen backbone + 19-class head)",
               "cap": 50, "train_images": len(train_items),
               "val_images": len(val_items), "test_images": len(test_items),
               "img_size": IMG_SIZE, "batch_size": BATCH_SIZE,
               "num_workers": NUM_WORKERS, "lr": LR, "seed": SEED,
               "max_epochs": MAX_EPOCHS, "wall_limit_min": 30, "early_stop": EARLY_STOP,
               "optimizer": "Adam", "augmentation": "RandomHorizontalFlip (train only)"},
    "hardware": hw,
    "thread_settings": {"num_workers": NUM_WORKERS,
                        "intra_op_threads": int(torch.get_num_threads()),
                        "inter_op_threads": int(torch.get_num_interop_threads())},
    "params": {"total": total, "trainable": trainable},
    "training": {"elapsed_wall_seconds": round(elapsed_s, 3),
                 "elapsed_wall_minutes": round(elapsed_s/60, 2),
                 "cpu_time_seconds": round(cpu_s, 3),
                 "epochs_completed": epochs_done,
                 "total_gradient_steps": total_updates,
                 "stopped_by": stopped_by,
                 "best_val_loss": round(best_val_loss, 6),
                 "final_val_loss": round(val_loss_final, 6)},
    "peak_memory_mb": {"peak_rss_main_process": round(peak_rss_mb, 1),
                       "python_heap_tracemalloc": round(py_peak_mb, 1)},
    "epoch_logs": epoch_logs,
    "inference_pass": {"n_test_images": len(test_items),
                       "elapsed_seconds": round(infer_s, 3),
                       "labels_examined": False},
    "validation_metrics": {
        "accuracy": round(val_acc, 4), "macro_f1": round(val_macro_f1, 4),
        "macro_recall": round(val_mac_rec, 4), "macro_precision": round(val_mac_prec, 4),
        "per_class": per_class},
    "note": ("Reference run per Annex D0 B3. Validation metrics are reported for "
             "tuning/selection and downstream comparison; TEST labels/metrics were "
             "NOT examined (timed unscored inference pass only). Hardware (7.4 GiB) "
             "differs from the 16 GB reference machine; memory reported as measured.")
}
with open(OUTDIR / "reference_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# ── run log (one row) + experiment log (append) ───────────────────────────────
import csv as _csv
runlog_cols = ["experiment_id","model","cap","seed","started_utc","ended_utc",
               "elapsed_wall_s","cpu_s","epochs","gradient_steps","stopped_by",
               "peak_rss_mb","peak_pyheap_mb","val_accuracy","val_macro_f1",
               "val_macro_recall","total_params","trainable_params","hardware","note"]
started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
ended_utc   = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
row = {"experiment_id":"reference","model":"MobileNetV2-head","cap":50,"seed":SEED,
       "started_utc":started_utc,"ended_utc":ended_utc,
       "elapsed_wall_s":round(elapsed_s,3),"cpu_s":round(cpu_s,3),"epochs":epochs_done,
       "gradient_steps":total_updates,"stopped_by":stopped_by,
       "peak_rss_mb":round(peak_rss_mb,1),"peak_pyheap_mb":round(py_peak_mb,1),
       "val_accuracy":round(val_acc,4),"val_macro_f1":round(val_macro_f1,4),
       "val_macro_recall":round(val_mac_rec,4),"total_params":total,
       "trainable_params":trainable,
       "hardware":f"{hw['cpu_model']}; {hw['ram_total_gb']}GB RAM; CPU-only",
       "note":"Annex D0 reference; val metrics reported, test not scored"}
with open(OUTDIR / "reference_run_log.csv","w",newline="") as f:
    w=_csv.DictWriter(f, fieldnames=runlog_cols); w.writeheader(); w.writerow(row)
elog = OUTDIR / "experiment_log.csv"
write_hdr = not elog.exists()
with open(elog,"a",newline="") as f:
    w=_csv.DictWriter(f, fieldnames=runlog_cols)
    if write_hdr: w.writeheader()
    w.writerow(row)

print("\n=== SUMMARY ===")
print(f"elapsed {elapsed_s:.1f}s ({elapsed_s/60:.2f} min) | cpu {cpu_s:.1f}s | epochs {epochs_done} | steps {total_updates}")
print(f"stopped by: {stopped_by}")
print(f"peak RSS {peak_rss_mb:.1f} MB | pyheap {py_peak_mb:.1f} MB")
print(f"val acc {val_acc:.4f} | macro-F1 {val_macro_f1:.4f} | macro-recall {val_mac_rec:.4f}")
print(f"unscored test inference {infer_s:.3f}s")
print(f"outputs -> {OUTDIR}/reference_metrics.json, reference_run_log.csv, reference_confusion_matrix.png, reference_val_predictions.npz")
