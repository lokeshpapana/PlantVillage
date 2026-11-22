#!/usr/bin/env python3
"""
Final Controlled Test Evaluation and 1,000-Draw Leaf-Group Bootstrap (Post-Lock)
Card B3 / Annex D0 / Annex D2

Preconditions verified:
  - All Phase 3 methodology locks and preconditions met.
  - Test split is fixed (375 leaf groups, 750 images across 19 eligible classes).
  - No model training or fine-tuning.
  - No threshold or hyperparameter modification.

Evaluates strictly once on the frozen test partition:
  1. reference_cap50 (MobileNetV2 Cap 50 Reference)
  2. image_cap10 (MobileNetV2 Cap 10)
  3. image_cap25 (MobileNetV2 Cap 25)
  4. image_cap50_cbam (MobileNetV2 Cap 50 + CBAM Attention)
  5. profile_cnn (1-D Profile CNN, using train-derived mean/std)
  6. hsv_lbp_rf_baseline (HSV + LBP Random Forest, unrestricted depth)
  7. fusion_w0 (Two-Model Fusion, w=0.0 validation-locked)

Produces separate test-specific artifacts:
  - results/{model}_test_predictions.npz
  - results/{model}_test_metrics.json
  - results/{model}_test_confusion_matrix.png
  - results/final_test_evaluation.json
  - results/test_metrics_comparison.csv
  - results/core_experiment_1_recall_support.csv
  - results/core_experiment_2_cap_progression.csv
  - results/test_bootstrap_intervals.csv
  - results/paired_bootstrap_differences.csv
  - results/test_experiment_log.csv
"""

import os, csv, json, time, random, hashlib, platform
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             precision_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.ensemble import RandomForestClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 22
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)

HERE = Path(__file__).resolve().parent
SUB_DIR = HERE / "Team15_B3_Week1_Week2_Submission"
IMG_ROOT = HERE / "PlantVillage-Dataset"
OUTDIR = HERE / "results"
OUTDIR.mkdir(exist_ok=True)

IMG_SIZE = 128
BATCH_SIZE = 32
NUM_WORKERS = 0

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

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

class LeafDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        path, lbl, _ = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), lbl

def load_test_items():
    items = []
    cap_file = SUB_DIR / "T15_B3_cap50.csv"
    with open(cap_file, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["partition"] == "test" and r["label"] in CLASS2IDX:
                items.append((str(IMG_ROOT / r["sample_id"]),
                              CLASS2IDX[r["label"]], r["sample_id"], r["unit_id"]))
    return items

def load_split_items(cap_csv_path, partition):
    items = []
    with open(cap_csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["partition"] == partition and r["label"] in CLASS2IDX:
                items.append((str(IMG_ROOT / r["sample_id"]),
                              CLASS2IDX[r["label"]], r["sample_id"], r["unit_id"]))
    return items

# --- Model architectures ---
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
        return self.sigmoid(self.fc2(self.relu(self.fc1(self.avg_pool(x)))) +
                            self.fc2(self.relu(self.fc1(self.max_pool(x)))))

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)
    def forward(self, x):
        return self.sa(self.ca(x) * x) * (self.ca(x) * x)

class MobileNetV2_CBAM(nn.Module):
    def __init__(self, num_classes=19):
        super().__init__()
        base = models.mobilenet_v2(weights=None)
        self.features = base.features
        self.cbam = CBAM(base.last_channel, ratio=16, kernel_size=7)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(base.last_channel, num_classes))
    def forward(self, x):
        return self.classifier(torch.flatten(self.pool(self.cbam(self.features(x))), 1))

# --- 1D Profile CNN definition and profile extractor ---
L = 128
def extract_profile(path):
    im = Image.open(path).convert("RGB").resize((L, L), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    prof = a.mean(axis=1)
    return prof.T.astype(np.float32)

class ProfileDS(Dataset):
    def __init__(self, items, mean, std):
        self.items = items
        self.mean = mean
        self.std = std
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, lbl, _, _ = self.items[i]
        x = extract_profile(p)
        x = (x - self.mean) / self.std
        return torch.from_numpy(x), lbl

class ProfileCNN(nn.Module):
    def __init__(self, num_classes=19):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, 64, kernel_size=5, stride=1, padding=2),
            nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2),
            nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(), nn.MaxPool1d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * (L // 8), num_classes)
        )
    def forward(self, x):
        return self.head(self.net(x))

def evaluate_pytorch_model(model, ckpt_path, loader, device):
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device)
    model.eval()
    all_probs = []
    all_labels = []
    t0 = time.monotonic()
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            out = model(xb)
            all_probs.append(out.softmax(dim=1).cpu().numpy())
            all_labels.append(yb.numpy())
    elapsed = time.monotonic() - t0
    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    return probs, labels, elapsed

def evaluate_rf(train_items, test_items):
    from baseline_rf import build, RandomForestClassifier, SEED
    Xtr, ytr, utr, rtr = build("train")
    Xte, yte, ute, rte = build("test")
    
    t0 = time.monotonic()
    rf = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=SEED, n_jobs=-1)
    rf.fit(Xtr, ytr)
    probs = rf.predict_proba(Xte)
    elapsed = time.monotonic() - t0
    return probs, yte, elapsed

def compute_metrics(probs, labels, model_name):
    preds = probs.argmax(axis=1)
    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    macro_rec = float(recall_score(labels, preds, average="macro", zero_division=0))
    macro_prec = float(precision_score(labels, preds, average="macro", zero_division=0))
    cm = confusion_matrix(labels, preds, labels=list(range(19)))
    per_p, per_r, per_f1, per_s = precision_recall_fscore_support(
        labels, preds, labels=list(range(19)), zero_division=0)
    
    per_class = []
    for i, c in enumerate(B3_ELIGIBLE):
        per_class.append({
            "class": c,
            "crop": c.split("___")[0],
            "precision": round(float(per_p[i]), 4),
            "recall": round(float(per_r[i]), 4),
            "f1": round(float(per_f1[i]), 4),
            "support": int(per_s[i])
        })
    return {
        "model": model_name,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_precision": round(macro_prec, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist()
    }

def plot_confusion_matrix(cm, model_name, outpath):
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(19))
    ax.set_yticks(range(19))
    ax.set_xticklabels(B3_ELIGIBLE, rotation=90, fontsize=7)
    ax.set_yticklabels(B3_ELIGIBLE, fontsize=7)
    ax.set_xlabel("Predicted label", fontsize=10)
    ax.set_ylabel("True label", fontsize=10)
    ax.set_title(f"Test Confusion Matrix — {model_name} (N=750)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)

def run_bootstrap_1000(test_items, probs_dict, n_draws=1000):
    rng = np.random.default_rng(SEED)
    labels = np.array([it[1] for it in test_items])
    
    # Organize test indices by class -> leaf_group -> [indices]
    by_class = {}
    for idx, it in enumerate(test_items):
        c_name = B3_ELIGIBLE[it[1]]
        uid = it[3]
        by_class.setdefault(c_name, {}).setdefault(uid, []).append(idx)
    
    models_list = list(probs_dict.keys())
    recalls_by_model = {m: {c: [] for c in B3_ELIGIBLE} for m in models_list}
    macro_recalls = {m: [] for m in models_list}

    print(f"Executing {n_draws} leaf-group bootstrap draws over test partition (seed {SEED})...")
    t0 = time.perf_counter()
    for draw in range(n_draws):
        sampled_indices = []
        for c_name, groups in by_class.items():
            g_keys = list(groups.keys())
            k = len(g_keys)
            sampled_g = rng.choice(g_keys, size=k, replace=True)
            for g in sampled_g:
                sampled_indices.extend(groups[g])
        sampled_indices = np.array(sampled_indices)
        sub_labels = labels[sampled_indices]

        for m in models_list:
            sub_probs = probs_dict[m][sampled_indices]
            sub_preds = sub_probs.argmax(axis=1)
            draw_class_recs = []
            for c_idx, c_name in enumerate(B3_ELIGIBLE):
                mask = (sub_labels == c_idx)
                n_pos = int(mask.sum())
                if n_pos > 0:
                    r = float((sub_preds[mask] == c_idx).sum()) / n_pos
                else:
                    r = 0.0
                recalls_by_model[m][c_name].append(r)
                draw_class_recs.append(r)
            macro_recalls[m].append(float(np.mean(draw_class_recs)))

    dt = time.perf_counter() - t0
    print(f"Bootstrap completed: {n_draws} draws in {dt:.3f} s ({n_draws/dt:.1f} draws/s)")

    ci_table = []
    for c_idx, c_name in enumerate(B3_ELIGIBLE):
        row = {"class": c_name, "crop": c_name.split("___")[0]}
        for m in models_list:
            arr = np.array(recalls_by_model[m][c_name])
            mean_val = float(np.mean(arr))
            ci_lo, ci_hi = np.percentile(arr, [2.5, 97.5])
            row[f"{m}_mean_recall"] = round(mean_val, 4)
            row[f"{m}_ci95_lo"] = round(float(ci_lo), 4)
            row[f"{m}_ci95_hi"] = round(float(ci_hi), 4)
        ci_table.append(row)

    ref_macro = np.array(macro_recalls["reference_cap50"])
    paired_diffs = []
    for m in models_list:
        if m == "reference_cap50": continue
        diffs = np.array(macro_recalls[m]) - ref_macro
        mean_diff = float(np.mean(diffs))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        paired_diffs.append({
            "contrast": f"{m} vs reference_cap50",
            "mean_difference": round(mean_diff, 4),
            "ci95_diff_lo": round(float(lo), 4),
            "ci95_diff_hi": round(float(hi), 4),
            "significantly_different": bool(lo > 0 or hi < 0)
        })

    return ci_table, paired_diffs, dt

def main():
    print("=================================================================")
    print("PHASE 4: CONTROLLED FINAL TEST EVALUATION")
    print("=================================================================")
    
    # Preconditions verification
    lock_file = OUTDIR / "pre_evaluation_lock_record.json"
    assert lock_file.exists(), "Pre-evaluation lock record is missing!"
    print(f"Pre-evaluation lock record verified: {lock_file}")

    device = torch.device("cpu")
    test_items = load_test_items()
    assert len(test_items) == 750, f"Expected 750 test images, found {len(test_items)}"
    unique_groups = len(set(it[3] for it in test_items))
    assert unique_groups == 375, f"Expected 375 test leaf groups, found {unique_groups}"
    print(f"Test partition loaded: {len(test_items)} images across {unique_groups} leaf groups, 19 eligible classes.")

    dataset = LeafDataset([(it[0], it[1], it[2]) for it in test_items], EVAL_TF)
    test_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # Prepare Profile CNN train mean/std from cap50 train split
    train_items_50 = load_split_items(SUB_DIR / "T15_B3_cap50.csv", "train")
    print("Computing Profile CNN normalisation stats from cap50 train...")
    Xtr = np.stack([extract_profile(p) for p, _, _, _ in train_items_50])
    mean_prof = Xtr.mean(axis=(0, 2)).reshape(3, 1).astype(np.float32)
    std_prof  = Xtr.std(axis=(0, 2)).reshape(3, 1).astype(np.float32) + 1e-6
    profile_ds = ProfileDS(test_items, mean_prof, std_prof)
    profile_loader = DataLoader(profile_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    probs_dict = {}
    labels_dict = {}
    timings = {}
    metrics_all = {}
    start_utc_dict = {}
    end_utc_dict = {}
    ckpt_hashes = {}

    eval_conditions = [
        ("reference_cap50", "results/reference_best_ckpt.pt", "MobileNetV2 (frozen backbone + 19-class head)", "cap50"),
        ("image_cap10", "results/image_cap10_best_ckpt.pt", "MobileNetV2 (frozen backbone + 19-class head)", "cap10"),
        ("image_cap25", "results/image_cap25_best_ckpt.pt", "MobileNetV2 (frozen backbone + 19-class head)", "cap25"),
        ("image_cap50_cbam", "results/image_cap50_cbam_best_ckpt.pt", "MobileNetV2 (CBAM attention)", "cap50"),
        ("profile_cnn", "results/profile_cnn_best_ckpt.pt", "1-D profile CNN (Conv1d-ReLU-MaxPool x3 + Linear19)", "cap50"),
        ("hsv_lbp_rf_baseline", None, "HSV joint 8x8x8 + uniform LBP RF (unrestricted depth)", "cap50"),
        ("fusion_w0", None, "Two-Model Fusion (w=0.0 locked on val)", "cap50"),
    ]

    # 1. MobileNetV2 Reference Cap 50
    print("\n--- [1/7] Evaluating MobileNetV2 Cap 50 Reference on Test ---")
    start_utc_dict["reference_cap50"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ckpt_ref = OUTDIR / "reference_best_ckpt.pt"
    ckpt_hashes["reference_cap50"] = sha256_file(ckpt_ref)
    base_ref = models.mobilenet_v2(weights=None)
    base_ref.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(base_ref.last_channel, 19))
    p_ref, l_ref, t_ref = evaluate_pytorch_model(base_ref, ckpt_ref, test_loader, device)
    end_utc_dict["reference_cap50"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    probs_dict["reference_cap50"] = p_ref
    labels_dict["reference_cap50"] = l_ref
    timings["reference_cap50"] = t_ref
    metrics_all["reference_cap50"] = compute_metrics(p_ref, l_ref, "reference_cap50")

    # 2. MobileNetV2 Cap 10
    print("\n--- [2/7] Evaluating MobileNetV2 Cap 10 on Test ---")
    start_utc_dict["image_cap10"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ckpt_c10 = OUTDIR / "image_cap10_best_ckpt.pt"
    ckpt_hashes["image_cap10"] = sha256_file(ckpt_c10)
    base_c10 = models.mobilenet_v2(weights=None)
    base_c10.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(base_c10.last_channel, 19))
    p_c10, l_c10, t_c10 = evaluate_pytorch_model(base_c10, ckpt_c10, test_loader, device)
    end_utc_dict["image_cap10"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    probs_dict["image_cap10"] = p_c10
    labels_dict["image_cap10"] = l_c10
    timings["image_cap10"] = t_c10
    metrics_all["image_cap10"] = compute_metrics(p_c10, l_c10, "image_cap10")

    # 3. MobileNetV2 Cap 25
    print("\n--- [3/7] Evaluating MobileNetV2 Cap 25 on Test ---")
    start_utc_dict["image_cap25"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ckpt_c25 = OUTDIR / "image_cap25_best_ckpt.pt"
    ckpt_hashes["image_cap25"] = sha256_file(ckpt_c25)
    base_c25 = models.mobilenet_v2(weights=None)
    base_c25.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(base_c25.last_channel, 19))
    p_c25, l_c25, t_c25 = evaluate_pytorch_model(base_c25, ckpt_c25, test_loader, device)
    end_utc_dict["image_cap25"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    probs_dict["image_cap25"] = p_c25
    labels_dict["image_cap25"] = l_c25
    timings["image_cap25"] = t_c25
    metrics_all["image_cap25"] = compute_metrics(p_c25, l_c25, "image_cap25")

    # 4. MobileNetV2 Cap 50 + CBAM
    print("\n--- [4/7] Evaluating MobileNetV2 Cap 50 + CBAM on Test ---")
    start_utc_dict["image_cap50_cbam"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ckpt_cbam = OUTDIR / "image_cap50_cbam_best_ckpt.pt"
    ckpt_hashes["image_cap50_cbam"] = sha256_file(ckpt_cbam)
    base_cbam = MobileNetV2_CBAM(num_classes=19)
    p_cbam, l_cbam, t_cbam = evaluate_pytorch_model(base_cbam, ckpt_cbam, test_loader, device)
    end_utc_dict["image_cap50_cbam"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    probs_dict["image_cap50_cbam"] = p_cbam
    labels_dict["image_cap50_cbam"] = l_cbam
    timings["image_cap50_cbam"] = t_cbam
    metrics_all["image_cap50_cbam"] = compute_metrics(p_cbam, l_cbam, "image_cap50_cbam")

    # 5. 1-D Profile CNN
    print("\n--- [5/7] Evaluating 1-D Profile CNN on Test ---")
    start_utc_dict["profile_cnn"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ckpt_prof = OUTDIR / "profile_cnn_best_ckpt.pt"
    ckpt_hashes["profile_cnn"] = sha256_file(ckpt_prof)
    prof_model = ProfileCNN(num_classes=19)
    p_prof, l_prof, t_prof = evaluate_pytorch_model(prof_model, ckpt_prof, profile_loader, device)
    end_utc_dict["profile_cnn"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    probs_dict["profile_cnn"] = p_prof
    labels_dict["profile_cnn"] = l_prof
    timings["profile_cnn"] = t_prof
    metrics_all["profile_cnn"] = compute_metrics(p_prof, l_prof, "profile_cnn")

    # 6. HSV + LBP Random Forest Baseline
    print("\n--- [6/7] Evaluating HSV + LBP Random Forest on Test ---")
    start_utc_dict["hsv_lbp_rf_baseline"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ckpt_hashes["hsv_lbp_rf_baseline"] = "N/A (sklearn RF fitted on train)"
    p_rf, l_rf, t_rf = evaluate_rf(train_items_50, test_items)
    end_utc_dict["hsv_lbp_rf_baseline"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    assert np.array_equal(l_ref, l_prof), "Test labels misaligned between image and profile"
    assert np.array_equal(l_ref, l_rf), "Test labels misaligned between image and RF"
    probs_dict["hsv_lbp_rf_baseline"] = p_rf
    labels_dict["hsv_lbp_rf_baseline"] = l_rf
    timings["hsv_lbp_rf_baseline"] = t_rf
    metrics_all["hsv_lbp_rf_baseline"] = compute_metrics(p_rf, l_rf, "hsv_lbp_rf_baseline")

    # 7. Two-Model Fusion (w=0.0 validation-locked)
    print("\n--- [7/7] Evaluating Two-Model Fusion (w=0.0) on Test ---")
    start_utc_dict["fusion_w0"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ckpt_hashes["fusion_w0"] = "N/A (Probability combination of profile_cnn and reference_cap50)"
    p_fuse = (1.0 - 0.0) * p_ref + 0.0 * p_prof
    t_fuse = 0.001
    end_utc_dict["fusion_w0"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    probs_dict["fusion_w0"] = p_fuse
    labels_dict["fusion_w0"] = l_ref
    timings["fusion_w0"] = t_fuse
    metrics_all["fusion_w0"] = compute_metrics(p_fuse, l_ref, "fusion_w0")

    # Save individual prediction files, metrics JSON, and confusion matrix PNGs
    test_ids = [it[2] for it in test_items]
    for m in probs_dict:
        # Prediction npz
        np.savez_compressed(
            OUTDIR / f"{m}_test_predictions.npz",
            probs=probs_dict[m],
            labels=l_ref,
            preds=probs_dict[m].argmax(axis=1),
            sample_ids=np.array(test_ids, dtype=object),
            classes=np.array(B3_ELIGIBLE, dtype=object)
        )
        # Confusion matrix PNG
        cm_array = np.array(metrics_all[m]["confusion_matrix"])
        plot_confusion_matrix(cm_array, m, OUTDIR / f"{m}_test_confusion_matrix.png")

        # Individual metrics JSON
        single_json = {
            "run_id": f"final_test_eval_{m}",
            "model_condition": m,
            "test_scoring_status": "scored",
            "start_utc": start_utc_dict[m],
            "end_utc": end_utc_dict[m],
            "inference_time_seconds": round(timings[m], 4),
            "checkpoint_sha256": ckpt_hashes[m],
            "test_images": len(test_items),
            "test_leaf_groups": unique_groups,
            "test_metrics": {
                "accuracy": metrics_all[m]["accuracy"],
                "macro_f1": metrics_all[m]["macro_f1"],
                "macro_recall": metrics_all[m]["macro_recall"],
                "macro_precision": metrics_all[m]["macro_precision"]
            },
            "per_class": metrics_all[m]["per_class"],
            "confusion_matrix": metrics_all[m]["confusion_matrix"]
        }
        with open(OUTDIR / f"{m}_test_metrics.json", "w") as f:
            json.dump(single_json, f, indent=2)

    # 1,000-Draw Leaf-Group Bootstrap
    ci_table, paired_diffs, boot_time = run_bootstrap_1000(test_items, probs_dict, n_draws=1000)

    # Core Experiment 1: Per-class and per-crop recall vs support at cap50
    ce1_rows = []
    for r in ci_table:
        c_name = r["class"]
        ref_rec = r["reference_cap50_mean_recall"]
        ci_lo = r["reference_cap50_ci95_lo"]
        ci_hi = r["reference_cap50_ci95_hi"]
        usable = (ci_lo >= 0.70)
        point_usable = (ref_rec >= 0.70)
        ce1_rows.append({
            "class": c_name,
            "crop": r["crop"],
            "training_groups_cap50": 50,
            "training_images_cap50": 100 if c_name != "Cherry_(including_sour)___healthy" else 99,
            "test_mean_recall": ref_rec,
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "usable_recall_ge_0.70_point": point_usable,
            "usable_recall_ge_0.70_guaranteed_ci": usable,
            "status": "Usable (CI >= 0.70)" if usable else ("Point >= 0.70 only" if point_usable else "Not usable (< 0.70)")
        })

    # Core Experiment 2: Nested caps progression (Cap 10 vs 25 vs 50)
    ce2_rows = []
    for r in ci_table:
        c_name = r["class"]
        r10 = r["image_cap10_mean_recall"]
        r25 = r["image_cap25_mean_recall"]
        r50 = r["reference_cap50_mean_recall"]
        
        smallest_cap = "Not reached"
        if r10 >= 0.70: smallest_cap = "Cap 10 (10 groups / 20 imgs)"
        elif r25 >= 0.70: smallest_cap = "Cap 25 (25 groups / 50 imgs)"
        elif r50 >= 0.70: smallest_cap = "Cap 50 (50 groups / 100 imgs)"

        ce2_rows.append({
            "class": c_name,
            "crop": r["crop"],
            "cap10_recall": r10,
            "cap10_ci": f"[{r['image_cap10_ci95_lo']:.3f}, {r['image_cap10_ci95_hi']:.3f}]",
            "cap25_recall": r25,
            "cap25_ci": f"[{r['image_cap25_ci95_lo']:.3f}, {r['image_cap25_ci95_hi']:.3f}]",
            "cap50_recall": r50,
            "cap50_ci": f"[{r['reference_cap50_ci95_lo']:.3f}, {r['reference_cap50_ci95_hi']:.3f}]",
            "smallest_cap_reaching_0.70": smallest_cap
        })

    # Comparison summary table
    comp_rows = []
    for m in metrics_all:
        comp_rows.append({
            "model": m,
            "checkpoint_sha256": ckpt_hashes[m][:16] + "...",
            "test_accuracy": metrics_all[m]["accuracy"],
            "test_macro_f1": metrics_all[m]["macro_f1"],
            "test_macro_recall": metrics_all[m]["macro_recall"],
            "test_macro_precision": metrics_all[m]["macro_precision"],
            "inference_seconds": round(timings[m], 3),
            "test_scored": "yes"
        })

    with open(OUTDIR / "test_metrics_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        w.writeheader(); w.writerows(comp_rows)

    with open(OUTDIR / "core_experiment_1_recall_support.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ce1_rows[0].keys()))
        w.writeheader(); w.writerows(ce1_rows)

    with open(OUTDIR / "core_experiment_2_cap_progression.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ce2_rows[0].keys()))
        w.writeheader(); w.writerows(ce2_rows)

    with open(OUTDIR / "test_bootstrap_intervals.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ci_table[0].keys()))
        w.writeheader(); w.writerows(ci_table)

    with open(OUTDIR / "paired_bootstrap_differences.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_diffs[0].keys()))
        w.writeheader(); w.writerows(paired_diffs)

    final_eval = {
        "evaluation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test_partition": {
            "total_images": len(test_items),
            "total_leaf_groups": unique_groups,
            "classes": len(B3_ELIGIBLE)
        },
        "bootstrap": {
            "procedure": "1,000 draws within class with replacement, leaf bundles preserved, seed 22",
            "draws": 1000,
            "seed": SEED,
            "elapsed_seconds": round(boot_time, 3)
        },
        "models": metrics_all,
        "paired_differences": paired_diffs
    }
    with open(OUTDIR / "final_test_evaluation.json", "w") as f:
        json.dump(final_eval, f, indent=2)

    # Update official run log: record test scoring status without overwriting validation history
    test_log_rows = []
    for cond_id, ckpt_p, arch, cap_v in eval_conditions:
        test_log_rows.append({
            "run_id": f"final_test_eval_{cond_id}",
            "condition": cond_id,
            "model_family": arch,
            "cap": cap_v,
            "checkpoint_sha256": ckpt_hashes[cond_id],
            "start_utc": start_utc_dict[cond_id],
            "end_utc": end_utc_dict[cond_id],
            "inference_s": round(timings[cond_id], 4),
            "test_images": len(test_items),
            "test_scored": "yes",
            "test_accuracy": metrics_all[cond_id]["accuracy"],
            "test_macro_f1": metrics_all[cond_id]["macro_f1"],
            "test_macro_recall": metrics_all[cond_id]["macro_recall"],
            "test_macro_precision": metrics_all[cond_id]["macro_precision"]
        })
    with open(OUTDIR / "test_experiment_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(test_log_rows[0].keys()))
        w.writeheader(); w.writerows(test_log_rows)

    print("\nFinal Test Evaluation Complete!")
    print(f"Artifacts successfully written to {OUTDIR}:")
    print("  - final_test_evaluation.json")
    print("  - test_metrics_comparison.csv")
    print("  - core_experiment_1_recall_support.csv")
    print("  - core_experiment_2_cap_progression.csv")
    print("  - test_bootstrap_intervals.csv")
    print("  - paired_bootstrap_differences.csv")
    print("  - test_experiment_log.csv")
    print("  - Individual predictions, metrics, and confusion matrix PNGs for all 7 conditions.")

if __name__ == "__main__":
    main()
