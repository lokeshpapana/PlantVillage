# Project Proposal — Week 2
**22AIE304 Deep Learning · Team 15 · Card B3 · Track B (Crop Disease) · Strategy S1**
**Due: Friday 9 October 2026**

---

## 1. Problem Formulation and Research Questions

Published deep learning results on PlantVillage regularly report overall accuracy above 99% across 38 disease classes. Those figures are cited as evidence that automated crop disease diagnosis is essentially solved. Card B3 asks two harder, more specific questions that the headline metric obscures.

**Research Question 1 (Core Experiment 1):** *Within the 19 eligible classes, what is per-class and per-crop recall against training support at the reference cap? Which classes reach usable recall (≥ 0.70) and which do not?*

**Research Question 2 (Core Experiment 2):** *How does per-class recall change across nested training caps of 10, 25 and 50 leaf groups per class? What is the smallest cap at which each class first reaches usable recall?*

These questions are answered on a fixed, leaf-group-disjoint split. Results are reported per class and per crop species, with bootstrap uncertainty. This is explicitly a **supported-class study**: only the 19 eligible classes are included. No headline accuracy across all 38 classes is presented or targeted.

---

## 2. Datasets and Roles

**Primary (mandatory):** PlantVillage, authors' GitHub repository `raw/color/`, commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`, CC BY-SA 3.0 (Hughes & Salathé, 2015). Sole training and evaluation source for B3's core experiments.

**Secondary (optional):** Cropped-PlantDoc (`github.com/pratikkayal/PlantDoc-Dataset`, commit `5467f60`, CC BY 4.0). Not required for B3. If used in any later extension, the contaminated split, cross-split label conflicts and restricted label intersection documented on Card B1 all apply. Not used in the core experiments.

---

## 3. The 19 Eligible Classes (Annex D2)

Eligibility requires: (a) leaf-map coverage ≥ 99% of the class's images — i.e., the class has real leaf groups, not photograph-level `fallback_` IDs — and (b) at least 50 training leaf groups, 10 validation leaf groups and 10 test leaf groups in the issued split. Both conditions must hold; a `fallback_` ID groups one photograph, not one leaf, and cannot support a per-leaf learning curve.

Annex D2 confirms: **19 classes across 11 crop species are eligible.**

| # | Class (exact folder name) | Crop species | trG | vaG | teG |
|---|---|---|---|---|---|
| 1 | Apple___Apple_scab | Apple | 68 | 16 | 24 |
| 2 | Apple___healthy | Apple | 171 | 42 | 44 |
| 3 | Blueberry___healthy | Blueberry | 102 | 25 | 33 |
| 4 | Cherry_(including_sour)___healthy | Cherry | 72 | 18 | 15 |
| 5 | Grape___Black_rot | Grape | 203 | 50 | 42 |
| 6 | Grape___Esca_(Black_Measles) | Grape | 220 | 55 | 71 |
| 7 | Grape___Leaf_blight_(Isariopsis_Leaf_Spot) | Grape | 175 | 43 | 51 |
| 8 | Orange___Haunglongbing_(Citrus_greening) | Orange | 651 | 162 | 178 |
| 9 | Peach___Bacterial_spot | Peach | 202 | 50 | 80 |
| 10 | Pepper,_bell___Bacterial_spot | Pepper | 118 | 29 | 28 |
| 11 | Pepper,_bell___healthy | Pepper | 108 | 27 | 32 |
| 12 | Potato___Early_blight | Potato | 168 | 41 | 41 |
| 13 | Potato___Late_blight | Potato | 158 | 39 | 53 |
| 14 | Soybean___healthy | Soybean | 330 | 82 | 97 |
| 15 | Strawberry___healthy | Strawberry | 76 | 19 | 20 |
| 16 | Tomato___Bacterial_spot | Tomato | 339 | 84 | 109 |
| 17 | Tomato___Early_blight | Tomato | 158 | 39 | 54 |
| 18 | Tomato___Leaf_Mold | Tomato | 156 | 39 | 43 |
| 19 | Tomato___Spider_mites Two-spotted_spider_mite | Tomato | 272 | 67 | 80 |

trG/vaG/teG = leaf groups (uncapped, from issued split). Source: `PlantVillage_class_support.csv`, column `B3_eligible == True`.

**Six fully-mapped classes excluded (below the ≥ 50 trG support floor):** Apple black rot (44 trG), Apple cedar rust (45 trG), Cherry powdery mildew (43 trG), Peach healthy (36 trG), Potato healthy (24 trG), Raspberry healthy (18 trG). The 13 classes with partial or absent leaf-map coverage are excluded on coverage grounds. Both exclusions are stated in all results.

**Eligible class universe is fixed before modelling and is not adjusted after any model results are seen.**

---

## 4. Split Protocol (Annex D2 — leaf-group split)

**Split unit:** the leaf group. All images of one physical leaf always belong to exactly one partition.

**Construction (three rules, Annex D2):**
1. Leaf IDs from `leaf-map.json` using the authors' Hugging Face loader convention (remove `_final_masked`; keep the part after the last `___`; cut at `copy`; remove extension, strip spaces, look up lower-cased stem; take a single suggestion or the one containing the class folder name; otherwise `fallback_<stem>`).
2. Published Hugging Face train/test lists used as the starting point; any leaf ID found on both sides moved wholly to training (repairs 243 test images in 227 stems).
3. Within training, per class, leaf IDs sorted by SHA-256 digest of `"22|<leaf_id>"` (UTF-8, ascending); first ⌊20%⌋ moved to validation.

**Issued file governs:** `PlantVillage_color_split.csv` (54,305 rows, SHA-256 `dfca1873…13fe`). Hash ordering is deterministic; not redrawn.

**B3-specific capped split (Annex D2):**
- Use the first 10 / 25 / 50 training groups per class in the fixed hash order; smaller sets are nested inside larger.
- To bound multiple views: keep the first two images per selected leaf group, in ascending order of the issued `path`, at all caps.
- Validation and test: up to 20 groups per class; same two-image-per-group bound.
- **Validation and test partitions stay fixed across every training cap** (Card B3).

**Capped image counts (computed from issued split, verified):**

| Cap | Training groups | Training images | Val groups | Val images | Test groups | Test images |
|---|---|---|---|---|---|---|
| 10 | 190 | 380 | 373 | 746 | 375 | 750 |
| 25 | 475 | 949 | 373 | 746 | 375 | 750 |
| **50 (reference)** | **950** | **1,899** | **373** | **746** | **375** | **750** |

Val and test counts are the same at all caps. These are the exact figures from Annex D2, confirmed by script.

---

## 5. Baseline Method

**HSV colour histograms + LBP texture features + Random Forest (Annex D0 defaults).**
- HSV histogram: 8 × 8 × 8 bins → 512-dimensional feature
- LBP: P=8, R=1, uniform patterns, normalised histogram → 10-dimensional feature
- Combined: 522-dimensional feature vector
- RF: 200 trees; maximum depth selected from {10, 20, unrestricted} on validation macro-F1; seed 22
- Fitted on the 50-group training cap (950 groups / 1,899 images); val and test are the same fixed sets used by the neural models
- Classical fitting shares the 60-minute elapsed allowance (Annex D0)

---

## 6. Required Models

All neural fits: seed 22, at most 30 epochs or 30 minutes elapsed per fit (whichever occurs first), early stopping after 5 non-improving validation checks, best validation checkpoint kept.

**Model 1 — 1-D colour/texture profile CNN.** A 1-D CNN on a physically justified profile: the per-channel (R, G, B) mean pixel intensity along the horizontal axis of the 128×128 resized image, giving a 128 × 3 = 384-point signal. Captures spatial colour layout and is a physically motivated reduction of the image along a meaningful axis (not an arbitrary re-encoding). Architecture: 3 × Conv1D–ReLU–MaxPool stacked layers, ≤ 250,000 trainable parameters, 19-class softmax output.

**Model 2 — 2-D transfer-learning CNN (reference model for the cap experiments).** MobileNetV2 at 128 × 128 input; backbone frozen first (train head only: global average pooling → Dense(19) → softmax); then optionally unfreeze only the last MobileNetV2 block within the same 30-epoch / 30-minute allowance. Pretrained weights: ImageNet (torchvision `DEFAULT`). Pretrained weight identity recorded. The frozen backbone's forward-pass time counts as compute.

**Model 3 — CBAM with ablation (attention host: image CNN, per Annex D0).** CBAM (Convolutional Block Attention Module: channel attention followed by spatial attention) inserted after the last trainable block of the 2-D model. The no-CBAM 50-group fit (Model 2 at cap 50) is already the ablation — no extra training fit is needed. Identical training settings for both.

**Fusion pair (profile model + image model, per Card B3).** Combine the class-probability outputs of Model 1 (1-D profile) and Model 2 (2-D image, no-CBAM, 50-group cap) with a single scalar weight *w* ∈ {0, 0.25, 0.50, 0.75, 1.00} selected on validation macro-F1 (ties: closest to 0.50). No test-time augmentation. Fusion adds no neural training fit.

---

## 7. Core Experiments

### Core Experiment 1 — Per-class and per-crop recall against training support
*(Card B3 exact wording: "Per-class and per-crop recall against training support for the fixed eligible class set in Annex D2. Usable recall means ≥0.70; report its leaf-group bootstrap interval and do not call a point estimate a guaranteed threshold.")*

**Protocol:** Train the 2-D MobileNetV2 (50-group reference cap: 950 groups / 1,899 images; no CBAM; seed 22) once on the 19-class training set. Evaluate on the fixed test set (375 groups / 750 images). Report:
- Per-class recall with actual test support (leaf groups and images)
- Per-class 95% bootstrap interval over test leaf groups: 1,000 draws within each class, preserving their two-image bundles, seed 22 — **from predictions already made, no retraining**
- Per-crop-species macro-recall (macro over classes in each crop)
- A plot of per-class recall vs training leaf-group count (the 50-group cap support)
- Classes with recall ≥ 0.70 flagged "usable"; those below flagged "not reached"
- Do not call a point estimate a guaranteed threshold; bootstrap intervals are always reported alongside

### Core Experiment 2 — Nested training caps for the 2-D image model
*(Card B3 exact wording: "Nested training caps of 10, 25 and 50 leaf groups per eligible class, fixed validation and test, for the 2-D image model. The 50-group condition is the reference.")*

**Protocol:** Train the 2-D MobileNetV2 (no CBAM; seed 22) **three times** — once at each cap — on the same fixed validation and test set:
- Cap 10: first 10 groups per class in hash order → 190 groups / 380 images
- Cap 25: first 25 groups per class → 475 groups / 949 images
- Cap 50 (reference): first 50 groups per class → 950 groups / 1,899 images
- Smaller sets are nested: cap-10 ⊂ cap-25 ⊂ cap-50

Report per-class recall at each cap with actual image counts, the smallest cap at which each class first reaches recall ≥ 0.70, and "not reached" where no cap achieves it. Include bootstrap intervals (same 1,000-draw procedure). No retraining for the bootstrap. Validation and test sets are identical across all three caps.

---

## 8. Primary Metrics and Uncertainty Procedure

**Primary:** per-class recall against support (primary per Card B3); macro-F1 over the fixed 19-class universe.

**Secondary:** per-class precision, per-class F1, accuracy (reported but not the headline).

**Macro-F1 rule (Annex D0):** uses the fixed declared label universe of 19 classes; zero contribution for an undefined per-class F1; explicit unsupported flag for any class with no test support (none expected given the eligibility filter).

**Uncertainty procedure (required, bounded — Card B3 / Annex D2):**
> "Report uncertainty on per-class recall by bootstrapping over leaf groups using predictions you already have. No repeated training."

Specifically: 1,000 draws of test leaf groups **within each class**, preserving their two-image bundles, seed 22. Report 2.5th–97.5th percentile intervals for recall and paired recall differences across caps. Interval width does not establish a universal sample requirement across classes or datasets.

---

## 9. Scope Caps and Planned Timeline to Results Freeze

**Scope caps (Card B3 / Annex D0):**
- Three training caps on the 2-D image model; one profile CNN; one CBAM; all run once
- **5 neural fits total:** cap-10 image, cap-25 image, cap-50 image (reference), profile CNN, CBAM
- 1 classical RF fit (at 50-group reference cap)
- No extra fits for bootstrap (post-hoc on existing predictions)
- ≤ 1,899 training images at the reference cap; ≤ 5 GB retained data (actual: 3.40 GB ✅)
- One architecture, one backbone (MobileNetV2)
- Eligible class universe fixed before modelling; never adjusted after scores

**Timeline to results freeze (Friday 13 November 2026):**

| Period | Milestone |
|---|---|
| Weeks 3–4 (12–23 Oct) | Implement and test 1-D profile CNN pipeline; RF baseline; confirm full data loader |
| Week 5 by 30 Oct | All required components running end-to-end: profile CNN, MobileNetV2 at 50-group cap, CBAM + ablation, fusion; preliminary run of Core Experiment 2 (cap comparison at at least one cap) |
| Weeks 6–7 (2–13 Nov) | Full Core Experiments 1 and 2; bootstrap uncertainty; per-class and per-crop error analysis; results frozen by end of Week 7 |

---

## 10. Literature

*(Attached separately. Minimum 10 references, at least 4 domain-specific. Must include: Hughes & Salathé 2015 PlantVillage paper; Woo et al. 2018 CBAM; Howard et al. 2017/2019 MobileNetV2; at least one crop disease domain paper per major crop present in the 19 classes; at least one paper on sample efficiency / learning curves for image classifiers. Reference list does not count against the two-page limit.)*

---
*All numbers from the issued split and support files. Baseline numbers are on a separate page.*
