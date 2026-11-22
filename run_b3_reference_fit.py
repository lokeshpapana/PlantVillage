"""
B3 Week-1 reference fit — Annex D0 specification
MobileNetV2 head at the 50-group cap, frozen backbone, seed 22.
Produces  b3_full_run_results.json  with every §7 field.

Usage:
    python run_b3_reference_fit.py

Requirements (already installed on this machine):
    torch==2.14.0+cpu, torchvision==0.29.0, Pillow==12.3.0,
    numpy==1.26.4, pandas==3.0.5

The script:
  - loads the 50-group capped training set (1,899 images)
  - trains MobileNetV2 head for at most 30 epochs or 30 wall-clock minutes
  - uses early stopping (5 non-improving val checks)
  - times the full fit with both wall-clock and process CPU time
  - times one unscored inference pass over the test set (750 images)
  - records training + validation loss per epoch
  - writes everything to b3_full_run_results.json
"""

import csv, hashlib, json, os, platform, sys, time, pathlib
import time as _time

# ── paths ─────────────────────────────────────────────────────────────────────
SPLIT_CSV = pathlib.Path(
    r'C:\Users\lokes\Downloads\Release_Bundle_RevD1'
    r'\Team15_B3_Week1_Week2_Submission\T15_B3_cap50.csv')
IMG_ROOT  = pathlib.Path(
    r'C:\Users\lokes\Downloads\Release_Bundle_RevD1'
    r'\PlantVillage-Dataset')
OUT_JSON  = pathlib.Path(
    r'C:\Users\lokes\Downloads\Release_Bundle_RevD1'
    r'\b3_full_run_results.json')

SEED          = 22
MAX_EPOCHS    = 30
WALL_LIMIT_S  = 30 * 60        # 30 minutes
EARLY_STOP    = 5              # non-improving val checks
BATCH_SIZE    = 32

# ── imports ───────────────────────────────────────────────────────────────────
import torch, torchvision
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

torch.manual_seed(SEED)

# ── dataset ───────────────────────────────────────────────────────────────────
B3_ELIGIBLE = [
    'Apple___Apple_scab','Apple___healthy','Blueberry___healthy',
    'Cherry_(including_sour)___healthy','Grape___Black_rot',
    'Grape___Esca_(Black_Measles)','Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Orange___Haunglongbing_(Citrus_greening)','Peach___Bacterial_spot',
    'Pepper,_bell___Bacterial_spot','Pepper,_bell___healthy',
    'Potato___Early_blight','Potato___Late_blight','Soybean___healthy',
    'Strawberry___healthy','Tomato___Bacterial_spot','Tomato___Early_blight',
    'Tomato___Leaf_Mold','Tomato___Spider_mites Two-spotted_spider_mite',
]
CLASS2IDX = {c: i for i, c in enumerate(B3_ELIGIBLE)}

def load_split(partition):
    items = []
    with open(SPLIT_CSV, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['partition'] == partition:
                img_path = IMG_ROOT / row['sample_id']
                lbl = CLASS2IDX[row['label']]
                items.append((img_path, lbl))
    return items

class LeafDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        path, lbl = self.items[i]
        img = Image.open(path).convert('RGB')
        return self.transform(img), lbl

TRAIN_TF = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
EVAL_TF = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

print('Loading datasets …')
train_items = load_split('train')
val_items   = load_split('val')
test_items  = load_split('test')
print(f'  train {len(train_items)}, val {len(val_items)}, test {len(test_items)}')

train_loader = DataLoader(LeafDataset(train_items, TRAIN_TF),
                          batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=False)
val_loader   = DataLoader(LeafDataset(val_items, EVAL_TF),
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(LeafDataset(test_items, EVAL_TF),
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ── model: frozen MobileNetV2 backbone + new head ────────────────────────────
model = models.mobilenet_v2(
    weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
for param in model.parameters():
    param.requires_grad = False
model.classifier = nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(model.last_channel, 19),
)
print(f'MobileNetV2 loaded. Trainable params: '
      f'{sum(p.numel() for p in model.parameters() if p.requires_grad):,}')

device = torch.device('cpu')
model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)

# ── training loop ─────────────────────────────────────────────────────────────
cpu_start  = _time.process_time()
wall_start = _time.monotonic()

best_val_loss  = float('inf')
no_improve     = 0
epoch_logs     = []
total_updates  = 0
stopped_by     = None

print(f'\nTraining (max {MAX_EPOCHS} epochs / 30 min) …')
for epoch in range(1, MAX_EPOCHS + 1):
    # ── wall-clock check ──
    elapsed_so_far = _time.monotonic() - wall_start
    if elapsed_so_far >= WALL_LIMIT_S:
        stopped_by = '30-min clock'
        print(f'  30-min limit reached before epoch {epoch}.')
        break

    # ── train ──
    model.train()
    train_loss = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out  = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        train_loss  += loss.item() * len(xb)
        total_updates += 1

        # mid-epoch wall-clock check
        if _time.monotonic() - wall_start >= WALL_LIMIT_S:
            stopped_by = '30-min clock'
            break
    if stopped_by:
        break

    train_loss /= len(train_items)

    # ── validate ──
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            val_loss += criterion(out, yb).item() * len(xb)
    val_loss /= len(val_items)

    epoch_logs.append({
        'epoch': epoch,
        'train_loss': round(train_loss, 6),
        'val_loss':   round(val_loss, 6),
    })
    print(f'  Epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} '
          f'| elapsed {_time.monotonic()-wall_start:.1f}s')

    # ── early stopping ──
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        no_improve = 0
        torch.save(model.state_dict(), OUT_JSON.parent / 'b3_best_ckpt.pt')
    else:
        no_improve += 1
        if no_improve >= EARLY_STOP:
            stopped_by = f'early stopping (5 non-improving val checks at epoch {epoch})'
            print(f'  Early stopping at epoch {epoch}.')
            break

    if epoch == MAX_EPOCHS:
        stopped_by = '30 epochs'

wall_end = _time.monotonic()
cpu_end  = _time.process_time()

elapsed_s  = wall_end - wall_start
cpu_s      = cpu_end  - cpu_start
epochs_done = len(epoch_logs)

# ── timed unscored inference pass over test set ───────────────────────────────
print('\nTimed inference pass over test set (labels NOT examined) …')
model.eval()
infer_start = _time.monotonic()
with torch.no_grad():
    for xb, _ in test_loader:
        _ = model(xb.to(device))
infer_elapsed = _time.monotonic() - infer_start
print(f'  Inference elapsed: {infer_elapsed:.3f} s')

# ── peak memory (RSS via tracemalloc or psutil) ───────────────────────────────
try:
    import tracemalloc
    # tracemalloc tracks Python heap; use process RSS if psutil available
    try:
        import psutil
        peak_mb = psutil.Process(os.getpid()).memory_info().rss / 1024**2
        peak_mb_source = 'psutil RSS'
    except ImportError:
        peak_mb = None
        peak_mb_source = 'unavailable (install psutil)'
except Exception:
    peak_mb = None
    peak_mb_source = 'unavailable'

# ── hardware info ─────────────────────────────────────────────────────────────
try:
    import cpuinfo
    cpu_model = cpuinfo.get_cpu_info().get('brand_raw', platform.processor())
except ImportError:
    cpu_model = platform.processor() or 'see Task Manager / CPU-Z'

import multiprocessing
cores = multiprocessing.cpu_count()

# ── write results ─────────────────────────────────────────────────────────────
results = {
    'hardware': {
        'cpu_model':   cpu_model,
        'cpu_cores':   cores,
        'ram_gb':      7.68,
        'os':          platform.platform(),
        'gpu':         'None (CPU only)',
    },
    'thread_settings': {
        'num_workers':    0,
        'intra_op_threads': torch.get_num_threads(),
        'inter_op_threads': torch.get_num_interop_threads(),
    },
    'training': {
        'elapsed_wall_seconds':  round(elapsed_s, 3),
        'elapsed_wall_minutes':  round(elapsed_s / 60, 2),
        'cpu_time_seconds':      round(cpu_s, 3),
        'epochs_completed':      epochs_done,
        'total_gradient_steps':  total_updates,
        'stopped_by':            stopped_by,
        'best_val_loss':         round(best_val_loss, 6),
    },
    'peak_memory_mb':      round(peak_mb, 1) if peak_mb else peak_mb_source,
    'epoch_logs':          epoch_logs,
    'inference_pass': {
        'n_images':              len(test_items),
        'elapsed_seconds':       round(infer_elapsed, 3),
        'labels_examined':       False,
    },
}

with open(OUT_JSON, 'w') as f:
    json.dump(results, f, indent=2)

print(f'\n=== SUMMARY ===')
print(f'Elapsed wall-clock : {elapsed_s:.1f} s  ({elapsed_s/60:.2f} min)')
print(f'CPU time           : {cpu_s:.1f} s')
print(f'Epochs completed   : {epochs_done}')
print(f'Gradient steps     : {total_updates}')
print(f'Stopped by         : {stopped_by}')
print(f'Peak memory        : {peak_mb_source if not peak_mb else f"{peak_mb:.1f} MB"}')
print(f'Inference elapsed  : {infer_elapsed:.3f} s')
print(f'\nResults written to: {OUT_JSON}')
print('Once this finishes, run:')
print('  python fill_section7.py')
print('to insert the numbers into T15_B3_ReadinessNote.docx.')
