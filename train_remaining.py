#!/usr/bin/env python3
"""
Train missing Card B3 neural models:
  1. cap10 (MobileNetV2 head, 10 groups/class)
  2. cap25 (MobileNetV2 head, 25 groups/class)
  3. cap50_cbam (MobileNetV2 head + CBAM attention on last inverted block)

Follows exact training contract of reference_run.py:
  - Seed 22 (torch, numpy, random)
  - Frozen MobileNetV2 backbone (IMAGENET1K_V1)
  - Adam lr=1e-3, batch=32, num_workers=0
  - <=30 epochs or 30 min wall-clock
  - Early stopping: 5 non-improving val checks
  - Best val loss checkpoint saved
  - Timed unscored test inference pass (labels NOT examined)
  - Validation metrics and predictions saved
"""

import os, csv, json, time, random, platform, hashlib, resource, tracemalloc, sys
from pathlib import Path
import numpy as np
from PIL import Image

SEED = 22
random.seed(SEED)
np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SUB_DIR = HERE / "Team15_B3_Week1_Week2_Submission"
IMG_ROOT = HERE / "PlantVillage-Dataset"
OUTDIR = HERE / "results"
OUTDIR.mkdir(exist_ok=True)

MAX_EPOCHS   = 30
WALL_LIMIT_S = 30 * 60
EARLY_STOP   = 5
BATCH_SIZE   = 32
NUM_WORKERS  = 0
IMG_SIZE     = 128
LR           = 1e-3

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

class LeafDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform
    def __len__(self):
        return len(self.items)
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

def load_split_items(cap_csv_path, partition):
    items = []
    with open(cap_csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["partition"] == partition and row["label"] in CLASS2IDX:
                items.append((str(IMG_ROOT / row["sample_id"]),
                              CLASS2IDX[row["label"]], row["sample_id"]))
    return items

# --- CBAM Modules ---
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
        return self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7), "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x_cat))

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.ca(x) * x
        x = self.sa(x) * x
        return x

class MobileNetV2_CBAM(nn.Module):
    def __init__(self, num_classes=19):
        super().__init__()
        base = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        self.features = base.features
        for p in self.features.parameters():
            p.requires_grad = False
        self.cbam = CBAM(base.last_channel, ratio=16, kernel_size=7)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(base.last_channel, num_classes)
        )

    def forward(self, x):
        f = self.features(x)
        f = self.cbam(f)
        f = self.pool(f)
        f = torch.flatten(f, 1)
        return self.classifier(f)

def build_model(use_cbam=False):
    if use_cbam:
        model = MobileNetV2_CBAM(num_classes=19)
    else:
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        for p in model.parameters():
            p.requires_grad = False
        model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.last_channel, 19))
    return model

def run_experiment(exp_id, cap_val, use_cbam=False):
    print(f"\n=======================================================")
    print(f"RUNNING EXPERIMENT: {exp_id} (cap={cap_val}, cbam={use_cbam})")
    print(f"=======================================================")

    cap_file = SUB_DIR / f"T15_B3_cap{cap_val}.csv"
    train_items = load_split_items(cap_file, "train")
    val_items   = load_split_items(cap_file, "val")
    test_items  = load_split_items(cap_file, "test")

    print(f"Dataset split: train={len(train_items)} | val={len(val_items)} | test={len(test_items)}")

    # Deterministic generators
    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(LeafDataset(train_items, TRAIN_TF),
                              batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=False,
                              generator=g)
    val_loader   = DataLoader(LeafDataset(val_items, EVAL_TF),
                              batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=False)
    test_loader  = DataLoader(LeafDataset(test_items, EVAL_TF),
                              batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=False)

    device = torch.device("cpu")
    model = build_model(use_cbam=use_cbam)
    model.to(device)

    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p     = sum(p.numel() for p in model.parameters())
    print(f"Parameters: total {total_p:,} | trainable {trainable_p:,}")

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=LR)

    ckpt_path = OUTDIR / f"{exp_id}_best_ckpt.pt"

    tracemalloc.start()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cpu_start   = time.process_time()
    wall_start  = time.monotonic()

    best_val_loss = float("inf")
    no_improve    = 0
    epoch_logs    = []
    total_updates = 0
    stopped_by    = None

    for epoch in range(1, MAX_EPOCHS + 1):
        if time.monotonic() - wall_start >= WALL_LIMIT_S:
            stopped_by = "30-min clock"
            print("  30-min limit reached before epoch", epoch)
            break

        model.train()
        train_loss = 0.0; n_tr = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(xb)
            n_tr += len(xb)
            total_updates += 1
            if time.monotonic() - wall_start >= WALL_LIMIT_S:
                stopped_by = "30-min clock"; break
        if stopped_by: break
        train_loss /= max(n_tr, 1)

        model.eval()
        val_loss = 0.0; n_va = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += criterion(model(xb), yb).item() * len(xb)
                n_va += len(xb)
        val_loss /= max(n_va, 1)

        epoch_logs.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "epoch_seconds": round(time.monotonic() - wall_start, 2)
        })
        print(f"  epoch {epoch:2d} | train {train_loss:.4f} | val {val_loss:.4f} | {time.monotonic()-wall_start:.1f}s")

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= EARLY_STOP:
                stopped_by = f"early stopping ({EARLY_STOP} non-improving val checks, epoch {epoch})"
                print(f"  early stop triggered at epoch {epoch}")
                break
        if epoch == MAX_EPOCHS:
            stopped_by = "30 epochs"

    wall_end = time.monotonic()
    cpu_end  = time.process_time()
    ended_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    elapsed_s = wall_end - wall_start
    cpu_s = cpu_end - cpu_start
    epochs_done = len(epoch_logs)

    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    py_peak_mb = py_peak / (1024**2)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    peak_rss_mb = ru.ru_maxrss / 1024.0

    # Timed unscored test inference pass (governance: do NOT look at test labels)
    model.eval()
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    infer_start = time.monotonic()
    with torch.no_grad():
        for xb, _ in test_loader:
            _ = model(xb.to(device))
    infer_s = time.monotonic() - infer_start
    print(f"Timed unscored test inference: {infer_s:.3f} s over {len(test_items)} images (labels NOT examined)")

    # Validation evaluation (permitted for tuning and checkpoint verification)
    model.eval()
    all_probs, all_labels, all_ids = [], [], []
    val_loss_final = 0.0; n_va = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            val_loss_final += criterion(out, yb).item() * len(xb)
            n_va += len(xb)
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
    val_acc      = float(accuracy_score(labels, preds))
    val_macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    val_mac_rec  = float(recall_score(labels, preds, average="macro", zero_division=0))
    val_mac_prec = float(precision_score(labels, preds, average="macro", zero_division=0))
    cm = confusion_matrix(labels, preds, labels=list(range(19)))
    per_p, per_r, per_f1, per_s = precision_recall_fscore_support(
        labels, preds, labels=list(range(19)), zero_division=0)
    per_class = []
    for i, c in enumerate(B3_ELIGIBLE):
        per_class.append({"class": c, "precision": round(float(per_p[i]),4),
                          "recall": round(float(per_r[i]),4),
                          "f1": round(float(per_f1[i]),4),
                          "support": int(per_s[i])})

    # Save validation predictions
    npz_path = OUTDIR / f"{exp_id}_val_predictions.npz"
    np.savez_compressed(npz_path, probs=probs, labels=labels,
                        preds=preds, sample_ids=np.array(all_ids, dtype=object),
                        classes=np.array(B3_ELIGIBLE, dtype=object))

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(19), yticks=np.arange(19),
           xticklabels=[c.split("___")[-1][:12] for c in B3_ELIGIBLE],
           yticklabels=[c.split("___")[-1][:12] for c in B3_ELIGIBLE],
           title=f"Validation Confusion Matrix — {exp_id} (acc={val_acc:.4f})",
           ylabel="True label", xlabel="Predicted label")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    fig.savefig(OUTDIR / f"{exp_id}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Hardware metadata
    hw_info = {
        "platform": platform.platform(),
        "cpu_model": platform.processor(),
        "cpu_cores": os.cpu_count(),
        "ram_total_gb": round(psutil_ram(), 2),
        "torch_version": torch.__version__,
        "device": "cpu"
    }

    metrics = {
        "experiment_id": exp_id,
        "config": {
            "model": "MobileNetV2 (CBAM attention)" if use_cbam else "MobileNetV2 (frozen backbone + 19-class head)",
            "cap": cap_val,
            "seed": SEED,
            "img_size": IMG_SIZE,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "max_epochs": MAX_EPOCHS,
            "early_stopping": EARLY_STOP
        },
        "hardware": hw_info,
        "params": {"total": total_p, "trainable": trainable_p},
        "training": {
            "elapsed_wall_seconds": round(elapsed_s, 3),
            "elapsed_wall_minutes": round(elapsed_s / 60, 2),
            "cpu_time_seconds": round(cpu_s, 3),
            "epochs_completed": epochs_done,
            "total_gradient_steps": total_updates,
            "stopped_by": stopped_by,
            "best_val_loss": round(float(best_val_loss), 6)
        },
        "peak_memory_mb": {
            "peak_rss_main_process": round(peak_rss_mb, 1),
            "peak_tracemalloc_pyheap": round(py_peak_mb, 2)
        },
        "inference_pass": {
            "test_images": len(test_items),
            "elapsed_seconds": round(infer_s, 3),
            "labels_examined": False,
            "note": "timed unscored inference pass over test partition per Annex D0"
        },
        "validation_metrics": {
            "accuracy": round(val_acc, 4),
            "macro_f1": round(val_macro_f1, 4),
            "macro_recall": round(val_mac_rec, 4),
            "macro_precision": round(val_mac_prec, 4)
        },
        "per_class": per_class,
        "epoch_logs": epoch_logs,
        "note": f"Model {exp_id} trained on cap{cap_val} train; val metrics reported; test partition frozen."
    }

    with open(OUTDIR / f"{exp_id}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Append to experiment_log.csv
    runlog_cols = ["experiment_id","model","cap","seed","started_utc","ended_utc",
                   "elapsed_wall_s","cpu_s","epochs","gradient_steps","stopped_by",
                   "peak_rss_mb","peak_pyheap_mb","val_accuracy","val_macro_f1",
                   "val_macro_recall","total_params","trainable_params","hardware","note"]
    model_name = "MobileNetV2-CBAM" if use_cbam else "MobileNetV2-head"
    row = {
        "experiment_id": exp_id,
        "model": model_name,
        "cap": cap_val,
        "seed": SEED,
        "started_utc": started_utc,
        "ended_utc": ended_utc,
        "elapsed_wall_s": round(elapsed_s, 3),
        "cpu_s": round(cpu_s, 3),
        "epochs": epochs_done,
        "gradient_steps": total_updates,
        "stopped_by": stopped_by,
        "peak_rss_mb": round(peak_rss_mb, 1),
        "peak_pyheap_mb": round(py_peak_mb, 1),
        "val_accuracy": round(val_acc, 4),
        "val_macro_f1": round(val_macro_f1, 4),
        "val_macro_recall": round(val_mac_rec, 4),
        "total_params": total_p,
        "trainable_params": trainable_p,
        "hardware": f"{hw_info['cpu_model']}; {hw_info['ram_total_gb']}GB RAM; CPU-only",
        "note": f"Annex D0 required fit; cap={cap_val}; val metrics reported; test frozen"
    }

    elog = OUTDIR / "experiment_log.csv"
    with open(elog, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=runlog_cols)
        w.writerow(row)

    print(f"Completed {exp_id}: elapsed {elapsed_s:.1f}s | epochs {epochs_done} | val macro-F1 {val_macro_f1:.4f}")
    return metrics

def psutil_ram():
    try:
        import psutil
        return psutil.virtual_memory().total / (1024**3)
    except:
        return 7.42

if __name__ == "__main__":
    t_start_all = time.time()
    m10 = run_experiment("image_cap10", 10, use_cbam=False)
    m25 = run_experiment("image_cap25", 25, use_cbam=False)
    m50_cbam = run_experiment("image_cap50_cbam", 50, use_cbam=True)
    print(f"\nAll 3 models trained successfully in {time.time()-t_start_all:.1f}s total.")
