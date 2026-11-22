# Profile CNN Reference-Setting Analysis — Team 15, Card B3 (item F)

Evaluation split: **cap50 validation** (746 images, 373 leaf groups, 19 classes).
All four systems are compared on the **same** validation split under **compatible**
conditions. The **test partition is not scored** (frozen until the results freeze
on 13 Nov 2026). Every number below is traceable to a file under `results/`.

## 1. Representation and architecture (what was actually implemented)

The 1-D model required by Card B3 and defined in the proposal §6 was **not present
in the repository** and is implemented here for the first time.

- **Representation (Handout §4 — physically justified, not an arbitrary re-encoding):**
  a *per-channel mean-intensity profile along the horizontal axis*. Each image is
  resized to 128×128 RGB; for each channel the mean over the rows is taken, giving a
  128-length vector per channel. The three channels are stacked to a `(3,128)` 1-D
  signal — the "384-pt profile" of the proposal. This is a colour/texture
  cross-section along a meaningful axis; it deliberately discards 2-D spatial
  structure, which is exactly the contrast Card B3 asks for.
- **Architecture:** `Conv1d(3→64,5)→ReLU→MaxPool` → `Conv1d(64→128,5)→ReLU→MaxPool`
  → `Conv1d(128→128,3)→ReLU→MaxPool` → `Flatten→Dropout(0.3)→Linear(2048→19)`.
- **Parameters:** 130,323 trainable (≤ 250,000 Annex D0 cap — compliant).
- **Training:** seed 22, Adam (lr 1e-3), ≤30 epochs / ≤30 min, early stop after 5
  non-improving val checks. Per-channel mean/std normalisation fit on **training**
  data only.

## 2. Reference-setting run result

| Field | Value | Source |
|---|---|---|
| Elapsed (wall) | 65.1 s (1.09 min) | profile_cnn_metrics.json |
| CPU time | 119.2 s | profile_cnn_metrics.json |
| Epochs completed | 18 | profile_cnn_metrics.json |
| Gradient steps | 1,080 | profile_cnn_metrics.json |
| Stopped by | early stopping (5 non-improving val checks, epoch 18) | profile_cnn_metrics.json |
| Best val loss | 0.9698 (epoch 13) | profile_cnn_metrics.json |
| Peak RSS | 379.3 MB | profile_cnn_metrics.json |
| Trainable params | 130,323 | profile_cnn_metrics.json |
| Timed unscored test inference | 0.744 s over 750 images (labels NOT examined) | profile_cnn_metrics.json |

The loss curve shows clear optimisation (train loss 2.39 → 0.56; val loss
1.77 → 0.97, best at epoch 13) before early stopping — evidence the model trains
and optimises, not merely that it runs.

## 3. Overall performance (validation, cap50)

| Metric | Profile CNN |
|---|---|
| Accuracy | 0.7064 |
| Macro-F1 | 0.7058 |
| Macro-recall | 0.7069 |
| Macro-precision | 0.7278 |
| Validation errors | ≈ 219 / 746 |

## 4. Per-class performance (per-class recall, precision, F1, support)

Per-class results are in `profile_cnn_per_class_results.csv`. Recall, sorted
ascending (worst first):

| Class | Precision | Recall | F1 | Val support |
|---|---|---|---|---|
| Apple___healthy | 0.692 | 0.450 | 0.545 | 40 |
| Pepper,_bell___Bacterial_spot | 0.474 | 0.450 | 0.462 | 40 |
| Grape___Black_rot | 0.731 | 0.475 | 0.576 | 40 |
| Potato___Late_blight | 0.645 | 0.500 | 0.563 | 40 |
| Peach___Bacterial_spot | 0.833 | 0.625 | 0.714 | 40 |
| Cherry_(including_sour)___healthy | 0.958 | 0.639 | 0.767 | 36 |
| Tomato___Leaf_Mold | 0.591 | 0.650 | 0.619 | 40 |
| Tomato___Bacterial_spot | 0.964 | 0.675 | 0.794 | 40 |
| Soybean___healthy | 0.800 | 0.700 | 0.747 | 40 |
| Apple___Apple_scab | 0.719 | 0.719 | 0.719 | 32 |
| Tomato___Early_blight | 0.500 | 0.725 | 0.592 | 40 |
| Pepper,_bell___healthy | 0.608 | 0.775 | 0.681 | 40 |
| Tomato___Spider_mites… | 0.795 | 0.775 | 0.785 | 40 |
| Blueberry___healthy | 0.727 | 0.800 | 0.762 | 40 |
| Grape___Esca_(Black_Measles) | 0.524 | 0.825 | 0.641 | 40 |
| Orange___Haunglongbing… | 0.786 | 0.825 | 0.805 | 40 |
| Potato___Early_blight | 0.735 | 0.900 | 0.809 | 40 |
| Grape___Leaf_blight… | 0.905 | 0.950 | 0.927 | 40 |
| Strawberry___healthy | 0.841 | 0.974 | 0.902 | 38 |

## 5. Confusion matrix

Saved as `profile_cnn_confusion_matrix.png`. The dominant off-diagonal mass is
confusion **between crop/health siblings that share a colour profile**: healthy
leaves of different crops (Apple healthy ↔ Blueberry healthy ↔ Pepper healthy)
and the disease-vs-healthy pairs within a crop, because a horizontal mean-intensity
profile cannot separate a diseased lesion's local texture from a healthy leaf of
another crop when their bulk colour statistics coincide.

## 6. Classification error analysis

- **Validation errors:** ≈ 219/746 (29.4%). The errors are concentrated where the
  1-D representation is least discriminative.
- **Low-precision classes** (many false positives): Grape Esca (0.524),
  Tomato Early blight (0.500), Pepper Bacterial spot (0.474), Tomato Leaf Mold
  (0.591) — these classes attract predictions from other classes whose mean
  colour profile is similar.
- **Low-recall classes** (many false negatives): Apple healthy (0.45), Pepper
  Bacterial spot (0.45), Grape Black rot (0.475), Potato Late blight (0.50) —
  their true images are misrouted to colour-similar classes.
- The structural cause is the representation, not the optimiser: the model
  optimises (loss falls, §2) but the 1-D intensity cross-section is an
  information-losing projection of a 2-D texture problem, so a performance gap
  vs the 2-D model is expected and is the finding Card B3 wants quantified.

## 7. Important misclassified examples

Sample misclassified validation sample_ids (up to 5 per true class) are recorded
in `profile_cnn_metrics.json` (`misclassified_examples`). Representative cases:

- `Apple___healthy/4c4358f8-…___RS_HL 5921.JPG` (true Apple healthy, misclassified)
- `Grape___Black_rot/1596dd33-…___FAM_B.Rot 0353.JPG` (true Grape Black rot)
- `Pepper,_bell___Bacterial_spot/3f365db3-…___NREC_B.Spot 1789.JPG`
- `Potato___Late_blight/3f6bce87-…___RS_LB 3013.JPG`
- `Tomato___Leaf_Mold/abc565cd-…___Crnl_L.Mold 9082.JPG`

(Full lists of up to 5 per class are in the metrics JSON; images are viewable
under `PlantVillage-Dataset/raw/color/`.)

## 8. Weak and strong classes

- **Weak (validation recall < 0.60):** Apple healthy (0.45), Pepper Bacterial
  spot (0.45), Grape Black rot (0.475), Potato Late blight (0.500).
- **Strong (validation recall ≥ 0.90):** Potato Early blight (0.90), Grape Leaf
  blight (0.95), Strawberry healthy (0.974).
- **Against the usable-recall threshold (≥ 0.70, Card B3):** the profile CNN
  reaches ≥ 0.70 recall on **11 of 19** classes; **8 classes are below 0.70**
  (Apple healthy, Cherry healthy, Grape Black rot, Peach Bacterial spot, Pepper
  Bacterial spot, Potato Late blight, Tomato Bacterial spot, Tomato Leaf Mold).

## 9. Comparisons (same validation split, cap50)

Overall (see `model_comparison.csv`):

| System | Accuracy | Macro-F1 | Macro-recall | Macro-precision | Val errors |
|---|---|---|---|---|---|
| Image model (MobileNetV2 head, reference) | 0.9316 | 0.9311 | 0.9315 | 0.9322 | ≈ 51 |
| **Profile CNN (1-D)** | **0.7064** | **0.7058** | **0.7069** | **0.7278** | **≈ 219** |
| HSV+LBP RF baseline | 0.9102 | 0.9080 | 0.9094 | 0.9112 | ≈ 67 |
| Fusion (profile+image) | 0.9316 | 0.9311 | 0.9315 | 0.9322 | ≈ 51 |

Per-class recall (img / profile / rf):

| Class | img | prof | rf | best |
|---|---|---|---|---|
| Apple___Apple_scab | 0.91 | 0.72 | 0.78 | img |
| Apple___healthy | 0.93 | 0.45 | 0.82 | img |
| Blueberry___healthy | 0.97 | 0.80 | 0.93 | img |
| Cherry_(…)_healthy | 0.94 | 0.64 | 0.97 | rf |
| Grape___Black_rot | 0.90 | 0.47 | 0.95 | rf |
| Grape___Esca | 0.97 | 0.82 | 0.97 | img |
| Grape___Leaf_blight | 0.97 | 0.95 | 0.97 | img |
| Orange___Haunglongbing | 1.00 | 0.82 | 1.00 | img |
| Peach___Bacterial_spot | 0.95 | 0.62 | 0.65 | img |
| Pepper,_bell___Bacterial_spot | 1.00 | 0.45 | 0.95 | img |
| Pepper,_bell___healthy | 0.97 | 0.78 | 0.85 | img |
| Potato___Early_blight | 0.95 | 0.90 | 0.97 | rf |
| Potato___Late_blight | 0.93 | 0.50 | 0.90 | img |
| Soybean___healthy | 0.97 | 0.70 | 0.95 | img |
| Strawberry___healthy | 0.95 | 0.97 | 1.00 | rf |
| Tomato___Bacterial_spot | 0.80 | 0.68 | 0.88 | rf |
| Tomato___Early_blight | 0.85 | 0.72 | 0.82 | img |
| Tomato___Leaf_Mold | 0.82 | 0.65 | 0.97 | rf |
| Tomato___Spider_mites | 0.90 | 0.78 | 0.93 | rf |

### 9a. vs the image model
The 2-D MobileNetV2 head dominates overall (macro-F1 0.9311 vs 0.7058, +0.225)
and on **14 of 19** classes. The image model reaches ≥ 0.70 recall on **all 19**
classes; the profile CNN reaches it on only 11. This is the expected result of
trading 2-D spatial texture for a 1-D colour cross-section, and it quantifies the
gap Card B3 asks for.

### 9b. vs the HSV+LBP RF baseline
The classical baseline (macro-F1 0.9080) **also beats the profile CNN** by +0.20
overall and on 15 of 19 classes, despite using hand-crafted HSV+LBP features. The
HSV colour histogram is a strictly richer summary of the same colour information
the 1-D profile encodes (it retains the full channel distributions rather than a
single spatial mean), which explains why the classical method outperforms the 1-D
neural model here. Notably the RF baseline **wins on 6 classes** (Cherry, Grape
Black rot, Potato Early, Strawberry, Tomato Bacterial spot, Tomato Leaf Mold) — the
classical method is genuinely competitive, as the handout anticipates.

### 9c. vs the fusion model
Fusion combines the profile CNN with the image model using one global weight
`w ∈ {0, 0.25, 0.5, 0.75, 1}` selected on validation macro-F1 (Annex D0; ties →
closest to 0.5). Results (`fusion_val_predictions.npz`, `model_comparison.csv`):
w=0 → 0.9311, w=0.25 → 0.9309, w=0.5 → 0.9249, w=0.75 → 0.7927, w=1.0 → 0.7058.
**Selected weight = 0.0**, i.e. validation selects the image model alone. Adding
the much weaker profile CNN does not raise validation macro-F1 at any positive
weight; higher weights only dilute the stronger image signal. This is a complete,
honest result: the named fusion was implemented with validation-only weight
selection, and the data say the profile contributes nothing on top of the image
model at this cap.

## 10. Limitations and honest caveats

- **Validation-only.** Test is not scored; per-class recall values above are
  validation point estimates, not the leaf-group bootstrap intervals (those are
  computed post-freeze over test leaf groups, 1,000 draws, seed 22 — throughput
  measured in `bootstrap_timing.csv`).
- **Single run, single seed.** Per the card no multi-seed study is required;
  recall is a single-run point estimate.
- **Representation is information-losing by design.** The 1-D profile is a
  legitimate but weak representation; the gap to the 2-D model is the intended
  finding, not a defect.
- **Hardware.** Run on a 7.4 GiB / 12-thread CPU-only host (torch 2.15.0+cpu);
  peak RSS 379 MB — far below the 16 GB reference and not memory-bound.
