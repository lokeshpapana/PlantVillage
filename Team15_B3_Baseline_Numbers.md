# Baseline Numbers — Team 15, Card B3
**HSV + LBP + Random Forest on the 50-group leaf-group split**

---

## Protocol (locked — do not change after any model results are seen)

**Feature extraction:**
- HSV histogram: 8 bins per channel (H, S, V) → 512-dimensional feature
- LBP: P=8, R=1, uniform patterns, normalised histogram → 10-dimensional feature
- Combined feature vector: 522 dimensions, computed per image, no augmentation

**Classifier:** Random Forest, 200 trees, seed 22.
Maximum depth selected from {10, 20, unrestricted} on validation macro-F1. Three declared settings, no more (Annex D0). All classical fitting shares the 60-minute elapsed allowance.

**Split:** the issued `PlantVillage_color_split.csv`, restricted to the 19 B3-eligible classes, at the 50-group training cap.
- Training: first 50 groups per class in SHA-256 hash order; first 2 images per group in ascending `path` order → **950 groups / 1,899 images**
- Validation: up to 20 groups per class; same 2-image bound → **373 groups / 746 images**
- Test: same → **375 groups / 750 images**

Validation and test are identical to those used in every neural experiment. Scaling/fitting on training data only. No test labels examined until the final evaluation run.

**Command to produce results:**
```
python baseline_rf.py \
    --split Release_Bundle_RevD1/TrackB/PlantVillage_color_split.csv \
    --cap 50 \
    --seed 22 \
    --depth_choices 10 20 unrestricted \
    --output results/baseline_rf_cap50.json
```
*(Script `baseline_rf.py` to be committed to the repository. Output JSON records per-class precision, recall, F1, macro-F1, accuracy, selected depth, and elapsed time.)*

---

## Results

> **ALL METRIC VALUES BELOW ARE TO BE MEASURED / FILLED AFTER LOCAL RUN.**
> The protocol, split, features and class universe are fully locked above.
> Do not fill any value here from a prior run on a different split.

### Overall (19-class, 50-group cap)

| Metric | Validation | Test |
|---|---|---|
| Macro-F1 | **TO BE MEASURED** | **TO BE MEASURED** |
| Macro-recall | **TO BE MEASURED** | **TO BE MEASURED** |
| Accuracy | **TO BE MEASURED** | **TO BE MEASURED** |
| RF max depth selected on val | **TO BE MEASURED** | — |

### Per-class results on the test set (375 groups / 750 images)

| Class | Precision | Recall | F1 | Test groups | Test images |
|---|---|---|---|---|---|
| Apple___Apple_scab | **TBM** | **TBM** | **TBM** | 24 | ≤48 |
| Apple___healthy | **TBM** | **TBM** | **TBM** | 44 | ≤88 |
| Blueberry___healthy | **TBM** | **TBM** | **TBM** | 33 | ≤66 |
| Cherry_(including_sour)___healthy | **TBM** | **TBM** | **TBM** | 15 | ≤30 |
| Grape___Black_rot | **TBM** | **TBM** | **TBM** | 42 | ≤84 |
| Grape___Esca_(Black_Measles) | **TBM** | **TBM** | **TBM** | 71 | ≤100* |
| Grape___Leaf_blight_(Isariopsis_Leaf_Spot) | **TBM** | **TBM** | **TBM** | 51 | ≤100* |
| Orange___Haunglongbing_(Citrus_greening) | **TBM** | **TBM** | **TBM** | 178 | ≤100* |
| Peach___Bacterial_spot | **TBM** | **TBM** | **TBM** | 80 | ≤100* |
| Pepper,_bell___Bacterial_spot | **TBM** | **TBM** | **TBM** | 28 | ≤56 |
| Pepper,_bell___healthy | **TBM** | **TBM** | **TBM** | 32 | ≤64 |
| Potato___Early_blight | **TBM** | **TBM** | **TBM** | 41 | ≤82 |
| Potato___Late_blight | **TBM** | **TBM** | **TBM** | 53 | ≤100* |
| Soybean___healthy | **TBM** | **TBM** | **TBM** | 97 | ≤100* |
| Strawberry___healthy | **TBM** | **TBM** | **TBM** | 20 | ≤40 |
| Tomato___Bacterial_spot | **TBM** | **TBM** | **TBM** | 109 | ≤100* |
| Tomato___Early_blight | **TBM** | **TBM** | **TBM** | 54 | ≤100* |
| Tomato___Leaf_Mold | **TBM** | **TBM** | **TBM** | 43 | ≤86 |
| Tomato___Spider_mites Two-spotted_spider_mite | **TBM** | **TBM** | **TBM** | 80 | ≤100* |

*TBM = to be measured. Test-group counts are from the issued split (uncapped); test-image counts are the 2-image-per-group bound applied to ≤20 groups per class. Classes marked * have more than 20 test groups; the cap limits actual images to ≤100 (20 groups × 2 images). Exact counts will be reported from the script output.*

### Elapsed time

| Stage | Elapsed | Notes |
|---|---|---|
| Feature extraction (train + val + test) | **TO BE MEASURED** | |
| RF depth selection on validation | **TO BE MEASURED** | Up to 3 declared depth settings |
| RF final fit on training | **TO BE MEASURED** | |
| Inference on test | **TO BE MEASURED** | |
| **Total classical elapsed** | **TO BE MEASURED** | Must fit within 60-min allowance (Annex D0) |

---

## Notes

- The RF is the honest non-DL comparison baseline. A result where the RF matches or outperforms the neural model at a low cap is a valid finding, not a failure.
- Feature extraction code is shared with Track B teammates (B1, B2) but each group runs it independently on its own split. B3's baseline uses only the 19-class eligible subset.
- No test labels are examined until the final run; depth selection uses validation only.
- Baseline results to be inserted here and committed to the repository before the Week-2 submission.

---
*All metric values marked TBM or "TO BE MEASURED" must be filled before submission. The split, feature extraction and training protocol are fully determined and may not be changed after any model results are seen.*


---

## Measured results — 1 November 2026 (validation only; test frozen until 13 Nov 2026 freeze)

Run command: `python baseline_rf.py --cap 50 --seed 22 --depth_choices 10 20 unrestricted`
(Architecture above is unchanged; LBP implemented in-house with NumPy, no scikit-image dependency.)

### Overall (19-class, 50-group cap) — VALIDATION

| Metric | Validation |
|---|---|
| Macro-F1 (primary) | **0.9080** |
| Macro-recall | **0.9094** |
| Accuracy | **0.9102** |
| RF max depth selected on val | **unrestricted** |

Depth selection on validation macro-F1 (three declared settings): depth 10 → 0.8844; depth 20 → 0.9037; unrestricted → **0.9080** (selected).

### Per-class validation results

Full per-class precision/recall/F1/support in `results/hsv_lbp_per_class_results.csv`. Validation support is **32–40 images / 16–20 leaf groups** per class (from `results/validation_support_by_class.csv`), correcting the earlier "30–80 / 15–50" placeholder.

### Elapsed time (must fit ≤ 60-min classical allowance — Annex D0)

| Stage | Elapsed |
|---|---|
| Feature extraction (train+val+test, 3,395 images) | 5.7 s |
| RF depth selection (3 fits) | 1.6 s |
| RF final fit (unrestricted) | 0.4 s |
| Validation inference | 0.1 s |
| **Total classical elapsed** | **7.9 s** (≪ 60-min allowance) |

### Test metrics

**Deferred** — test labels/metrics are not examined until the results freeze on 13 November 2026, per the data-governance protocol. The test partition (375 groups / 750 images) was untouched during selection.

### Environment

Python 3.14.3, Linux, torch 2.15.0+cpu (installed for this run), scikit-learn 1.9.1, Pillow 12.1.0, NumPy 2.4.6. Pinned versions in `requirements.txt`.

### Finding

The HSV+LBP Random Forest baseline is **genuinely competitive** with the MobileNetV2 image model on validation (macro-F1 0.9080 vs 0.9311) and **outperforms the 1-D profile CNN** (0.7058). Per the handout, a classical method that is competitive is a complete, fully-credited result — not a failure.
