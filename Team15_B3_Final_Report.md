# Which Leaf Diseases Are Hard, and How Many Training Images Do You Need? — Final Report

**Team 15 · Card B3 · Strategy S1 · Catalogue P45**  
**Course:** 22AIE304 Deep Learning · Revision D1  
**Authors:** R. Deekith (bl.sc.u4aie24059 / u4aie24059), K. Ravi (bl.sc.u4aie24062 / u4aie24062), P. Lokesh (bl.sc.u4aie24034 / u4aie24034)  
**Evaluation Status:** Controlled post-lock final test evaluation completed; test partition strictly unblinded once for final scoring; 1,000-draw leaf-group bootstrap completed. All figures are verified from saved predictions and execution run logs.

---

## Abstract

Published PlantVillage studies report >99% classification accuracy across 38 classes, but rely on random image splits prone to photographic leakage and class pooling. Under Card B3, we examine a leaf-group-disjoint split across 19 eligible classes to answer two questions: (1) which classes achieve usable recall (≥ 0.70) at a 50 leaf-group reference cap, and (2) how recall scales across nested caps of 10, 25, and 50 groups. Using MobileNetV2 with frozen backbones, 1-D profile CNNs, CBAM attention, and an HSV+LBP Random Forest baseline, we show that all 19 classes reach usable recall at the 50-group cap (94.00% test accuracy, macro-F1 0.9406), with 18/19 classes crossing ≥ 0.70 at just 10 groups per class (20 images). The classical baseline performs competitively (90.53% accuracy), while 1-D profiles underperform (66.93%). Attention and fusion provide negligible gains over the reference CNN (w = 0.0 locked).

---

## 1. Introduction and Research Question

Deep learning models for plant disease diagnosis frequently report near-perfect test accuracies when trained on standard benchmarks. However, the standard 80/20 train/test split in the original PlantVillage release [1, 2] splits images randomly rather than by physical specimen. Because multiple photographs are often taken of the same leaf under different orientations or lighting, naive random splits leak distinct photographs of identical leaves across partitions, inflating generalization estimates. Furthermore, aggregate accuracy metrics obscure the performance of rare or visually ambiguous disease classes.

Card B3 addresses these challenges by instituting a rigorous **leaf-group-disjoint protocol** restricted to the 19 classes with real leaf-group mappings. Card B3 poses two core empirical questions:
1. **Core Experiment 1:** At the 50 leaf-group reference cap (100 images per class), which of the 19 eligible classes reach usable recall (≥ 0.70) and which do not? Uncertainty is quantified via a 1,000-draw leaf-group bootstrap on the test partition.
2. **Core Experiment 2:** How does per-class recall progress across nested training caps of 10, 25, and 50 leaf groups per class ($10 \subset 25 \subset 50$), and what is the smallest cap at which each class first crosses the usable recall threshold?

To contextualize these deep representations, we compare:
- A transfer-learning 2-D CNN (**MobileNetV2** with a frozen backbone and trained classification head).
- A **1-D Profile CNN** operating on horizontal intensity profiles (information-loss control).
- An **HSV + LBP Random Forest** classical baseline.
- A **Convolutional Block Attention Module (CBAM)** variant paired with the reference model for ablation.
- A **Two-Model Fusion** combining spatial and profile representations ($w \in \{0, 0.25, 0.5, 0.75, 1\}$ locked on validation).

---

## 2. Dataset and Split Methodology

### 2.1 Dataset Provenance & Eligibility
We utilize the author-released PlantVillage dataset (`raw/color/`, commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`, CC BY-SA 3.0), containing 54,305 color images across 38 classes [1]. 

In accordance with Card B3 and Protocol Annex D2, class eligibility is strictly governed by physical leaf-map coverage:
- **Leaf-Group Universe:** A physical leaf group is defined by the authors' Hugging Face grouping loader (`leaf_grouping/leaf-map.json`).
- **Eligible Classes (19 classes across 11 crops):** Requires $\ge 50$ training, $\ge 10$ validation, and $\ge 10$ test real leaf groups, and $\ge 99\%$ leaf-map coverage. The 19 confirmed classes are: *Apple scab, Apple healthy, Blueberry healthy, Cherry healthy, Grape black rot, Grape esca, Grape leaf blight, Orange Haunglongbing, Peach bacterial spot, Pepper bacterial spot, Pepper healthy, Potato early blight, Potato late blight, Soybean healthy, Strawberry healthy, Tomato bacterial spot, Tomato early blight, Tomato leaf mold, and Tomato spider mites*.
- **Excluded Classes (19 classes):**
  - Six classes have real leaf maps but insufficient support ($<50$ training groups): *Apple black rot (44), Apple cedar rust (45), Cherry powdery mildew (43), Peach healthy (36), Potato healthy (24), Raspberry healthy (18)*.
  - Thirteen classes have missing or partial leaf maps ($<99\%$ coverage), where fallback IDs group photograph crops rather than physical leaves: all four *Corn* classes, *Grape healthy*, *Squash powdery mildew*, *Tomato mosaic virus*, *Tomato target spot*, *Strawberry leaf scorch*, *Tomato healthy*, *Tomato Septoria*, *Tomato yellow leaf curl*, and *Tomato late blight*.

### 2.2 Split Protocol and Leakage Repair
We use the issued frozen split `PlantVillage_color_split.csv` (SHA-256 `dfca1873a915eb5d3ce6bc3115922afdebd0ff172cddb0a0d65c96680aa813fe`), constructed via:
1. **Leakage Repair:** Annex D2 documents that the published split leaked 243 test images (187 in Corn healthy) across the partition boundary because crops of the same photo sat on both sides. In the issued split, any leaf ID appearing on both sides is moved wholly to training.
2. **Validation Carve:** Within training, leaf IDs are sorted by SHA-256 hex digest of `22|<leaf_id>`, and the first $\lfloor 20\% \rfloor$ are assigned to validation.
3. **Partition Support & Two-View Bound:** To prevent imbalance from multiple angles of the same leaf, exactly the first 2 images per leaf group (sorted by filepath) are retained across all partitions.
   - **Validation Partition (fixed across all caps):** 746 images across 373 leaf groups (32–40 images / 16–20 leaf groups per class).
   - **Test Partition (fixed across all caps):** 750 images across 375 leaf groups (30–40 images / 15–20 leaf groups per class).
   - **Training Caps (nested $10 \subset 25 \subset 50$):**
     - Cap 10: 190 leaf groups / 380 images (20 images/class).
     - Cap 25: 475 leaf groups / 949 images (50 images/class, 49 for Cherry).
     - Cap 50 (Reference): 950 leaf groups / 1,899 images (100 images/class, 99 for Cherry).
   - Zero leaf groups overlap across train, validation, or test partitions.

---

## 3. Methodologies

### 3.1 2-D Transfer Learning CNN (MobileNetV2 Reference)
- **Backbone:** MobileNetV2 pretrained on ImageNet-1k (`IMAGENET1K_V1`), resized to $128 \times 128$ px, normalized with ImageNet channel statistics.
- **Backbone State:** Frozen feature extractor (all inverted bottleneck blocks frozen).
- **Classification Head:** Trained head consisting of `Dropout(p=0.2)` followed by `Linear(in_features=1280, out_features=19)`.
- **Parameter Count:** 24,339 trainable parameters; 2,248,211 total parameters.
- **Augmentation:** `RandomHorizontalFlip(p=0.5)` applied during training only.

### 3.2 1-D Signal-Side Profile CNN
- **Representation:** A physically justified spatial profile cross-section (Handout §4). For each $128 \times 128$ RGB image, row-wise mean intensity is computed across each color channel, forming a $3 \times 128$ 1-D profile tensor (384 values per image).
- **Normalization:** Standardized using per-channel mean and standard deviation computed strictly from the Cap 50 training split ($\mu = [120.97, 126.18, 108.64]$, $\sigma = [31.50, 26.67, 34.37]$).
- **Architecture:** Three 1-D convolutional blocks:
  - `Conv1d(3, 64, kernel_size=5, padding=2)` $\to$ `ReLU` $\to$ `MaxPool1d(2)`
  - `Conv1d(64, 128, kernel_size=5, padding=2)` $\to$ `ReLU` $\to$ `MaxPool1d(2)`
  - `Conv1d(128, 128, kernel_size=3, padding=1)` $\to$ `ReLU` $\to$ `MaxPool1d(2)`
  - Linear classification head: `Flatten()` $\to$ `Dropout(p=0.3)` $\to$ `Linear(2048, 19)`.
- **Parameter Count:** 130,323 trainable parameters (fully compliant with the $\le 250,000$ from-scratch ceiling in Annex D0).

### 3.3 Classical Baseline: HSV + LBP Random Forest
- **Feature Extraction:**
  - Joint 3-D HSV color histogram: $8 \times 8 \times 8 = 512$ bins, normalized to unit $L_1$ norm.
  - Uniform Local Binary Patterns (LBP): circular radius $R=1$, neighbors $P=8$, yielding 10 uniform bins (0–8 transitions $\le 2$, plus non-uniform bin 9).
  - Concatenated feature vector: $512 + 10 = 522$ dimensions per image.
- **Model:** Random Forest with 200 trees, random seed 22.
- **Hyperparameter Selection:** Maximum depth selected from $\{10, 20, \text{unrestricted}\}$ based strictly on validation macro-F1:
  - Depth 10: Val Macro-F1 = 0.8844
  - Depth 20: Val Macro-F1 = 0.9037
  - Unrestricted (None): Val Macro-F1 = **0.9080** (selected).

### 3.4 Attention Mechanism and Ablation (CBAM)
- **Module:** Convolutional Block Attention Module (CBAM) [3], consisting of:
  - Channel Attention: Average and Max pooling along spatial dimensions, shared two-layer MLP with reduction ratio $r=16$, followed by sigmoid gating.
  - Spatial Attention: Channel-wise average and max projections concatenated ($2 \times H \times W$), followed by a $7 \times 7$ convolution and sigmoid gating.
- **Integration:** Inserted after the final 320-channel inverted residual block of MobileNetV2, before adaptive pooling and the classification head.
- **Ablation Comparator:** The no-attention MobileNetV2 Cap 50 Reference fit serves as the direct ablation control under identical training conditions.

### 3.5 Two-Model Fusion
- **Formulation:** Probability interpolation $P_{\text{fusion}} = (1 - w) P_{\text{reference}} + w P_{\text{profile}}$, where $w \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$. For $w = 0.0$, this is identical to the reference model's probabilities.
- **Validation Selection:**
  - $w=0.0$: Val Macro-F1 = **0.9311** (Val Acc = 0.9316)
  - $w=0.25$: Val Macro-F1 = 0.9309 (Val Acc = 0.9316)
  - $w=0.50$: Val Macro-F1 = 0.9249 (Val Acc = 0.9263)
  - $w=0.75$: Val Macro-F1 = 0.7927 (Val Acc = 0.7936)
  - $w=1.00$: Val Macro-F1 = 0.7058 (Val Acc = 0.7064)
- **Locked Choice:** $w = 0.0$ uniquely achieves the highest validation macro-F1.

### 3.6 Training and Execution Protocol
- **Optimizer:** Adam ($\text{lr} = 10^{-3}$, $\beta_1=0.9, \beta_2=0.999$, weight decay 0). Batch size 32. Cross-entropy loss.
- **Stopping Limits:** Protocol Annex D0 governs all fits: at most 30 epochs or 30 minutes wall-clock time per fit; early stopping after 5 non-improving validation checks. Checkpoint with lowest validation loss is preserved.
- **Deterministic Execution:** Seed 22 pinned across PyTorch, NumPy, and Python `random`; PyTorch deterministic algorithms enabled.

---

## 4. Validation Evidence and Pre-Evaluation Lock

All model and hyperparameter choices were locked based solely on the validation partition ($N=746$ images). Metrics recalculated independently from raw saved prediction files match saved reports with zero discrepancy:

| Model Condition | Val Accuracy | Val Macro-F1 | Val Macro-Recall | Val Macro-Precision | Errors / $N$ | Training Time |
|---|---|---|---|---|---|---|
| **MobileNetV2 Ref (Cap 50)** | **0.9316** | **0.9311** | **0.9315** | **0.9322** | 51 / 746 | 513.3 s |
| **MobileNetV2 Cap 10** | 0.8204 | 0.8186 | 0.8208 | 0.8216 | 134 / 746 | 330.5 s |
| **MobileNetV2 Cap 25** | 0.9182 | 0.9171 | 0.9182 | 0.9204 | 61 / 746 | 527.4 s |
| **MobileNetV2 Cap 50 + CBAM** | 0.9249 | 0.9240 | 0.9245 | 0.9258 | 56 / 746 | 509.5 s |
| **1-D Profile CNN** | 0.7064 | 0.7058 | 0.7069 | 0.7278 | 219 / 746 | 65.1 s |
| **HSV + LBP Random Forest** | 0.9102 | 0.9080 | 0.9094 | 0.9112 | 67 / 746 | 7.9 s |
| **Two-Model Fusion ($w=0.0$)** | 0.9316 | 0.9311 | 0.9315 | 0.9322 | 51 / 746 | 0.001 s |

Fusion timing note: The recorded 0.001 s represents only the probability-array combination operation using pre-computed model outputs. It excludes model inference. Based on the separately measured reference and Profile CNN inference times, the estimated sequential inference-plus-combination time is 5.510 + 0.952 + 0.001 = 6.463 s. This is a derived estimate, not an independently measured end-to-end fusion latency.

---

## 5. Final Controlled Test Results

Following the formal Phase 3 methodology freeze, each locked model was evaluated exactly once on the frozen test partition (750 images, 375 leaf groups). 

### 5.1 Headline Test Metrics Comparison
From [`results/test_metrics_comparison.csv`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/test_metrics_comparison.csv):

| Model Condition | Test Accuracy | Test Macro-F1 | Test Macro-Recall | Test Macro-Precision | Errors / $N$ | Inference Elapsed |
|---|---|---|---|---|---|---|
| **MobileNetV2 Reference (Cap 50)** | **0.9400** | **0.9406** | **0.9408** | **0.9428** | 45 / 750 | 5.510 s |
| **MobileNetV2 Cap 10** | 0.8493 | 0.8504 | 0.8513 | 0.8520 | 113 / 750 | 5.511 s |
| **MobileNetV2 Cap 25** | 0.9293 | 0.9302 | 0.9303 | 0.9328 | 53 / 750 | 5.943 s |
| **MobileNetV2 Cap 50 + CBAM** | 0.9400 | 0.9405 | 0.9408 | 0.9421 | 45 / 750 | 7.291 s |
| **1-D Profile CNN** | 0.6693 | 0.6605 | 0.6693 | 0.6838 | 248 / 750 | 0.952 s |
| **HSV + LBP Random Forest** | 0.9053 | 0.9049 | 0.9053 | 0.9078 | 71 / 750 | 0.523 s |
| **Two-Model Fusion ($w=0.0$)** | 0.9400 | 0.9406 | 0.9408 | 0.9428 | 45 / 750 | 0.001 s |

### 5.2 Core Experiment 1: Usable Recall vs. Support at Reference Cap 50
Card B3 establishes usable recall as $\ge 0.70$. Uncertainty is reported via 1,000 leaf-group bootstrap draws over test predictions ([`results/core_experiment_1_recall_support.csv`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/core_experiment_1_recall_support.csv)):

| Class Name | Crop Species | Train Images | Test Support | Test Point Recall | 95% Bootstrap CI | Usable Status |
|---|---|---|---|---|---|---|
| `Apple___Apple_scab` | Apple | 100 | 40 | 0.9500 | [0.875, 1.000] | **Usable (CI $\ge$ 0.70)** |
| `Apple___healthy` | Apple | 100 | 40 | 0.9250 | [0.850, 1.000] | **Usable (CI $\ge$ 0.70)** |
| `Blueberry___healthy` | Blueberry | 100 | 40 | 0.9750 | [0.925, 1.000] | **Usable (CI $\ge$ 0.70)** |
| `Cherry_(including_sour)___healthy` | Cherry | 99 | 30 | 1.0000 | [1.000, 1.000] | **Usable (CI $\ge$ 0.70)** |
| `Grape___Black_rot` | Grape | 100 | 40 | 0.9000 | [0.800, 0.975] | **Usable (CI $\ge$ 0.70)** |
| `Grape___Esca_(Black_Measles)` | Grape | 100 | 40 | 0.9250 | [0.800, 1.000] | **Usable (CI $\ge$ 0.70)** |
| `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | Grape | 100 | 40 | 1.0000 | [1.000, 1.000] | **Usable (CI $\ge$ 0.70)** |
| `Orange___Haunglongbing_(Citrus_greening)` | Orange | 100 | 40 | 0.9500 | [0.850, 1.000] | **Usable (CI $\ge$ 0.70)** |
| `Peach___Bacterial_spot` | Peach | 100 | 40 | 0.9750 | [0.925, 1.000] | **Usable (CI $\ge$ 0.70)** |
| `Pepper,_bell___Bacterial_spot` | Pepper, bell | 100 | 40 | 0.8750 | [0.749, 0.975] | **Usable (CI $\ge$ 0.70)** |
| `Pepper,_bell___healthy` | Pepper, bell | 100 | 40 | 0.9750 | [0.925, 1.000] | **Usable (CI $\ge$ 0.70)** |
| `Potato___Early_blight` | Potato | 100 | 40 | 0.9750 | [0.925, 1.000] | **Usable (CI $\ge$ 0.70)** |
| `Potato___Late_blight` | Potato | 100 | 40 | 0.8500 | [0.725, 0.950] | **Usable (CI $\ge$ 0.70)** |
| `Soybean___healthy` | Soybean | 100 | 40 | 0.9500 | [0.875, 1.000] | **Usable (CI $\ge$ 0.70)** |
| `Strawberry___healthy` | Strawberry | 100 | 40 | 1.0000 | [1.000, 1.000] | **Usable (CI $\ge$ 0.70)** |
| `Tomato___Bacterial_spot` | Tomato | 100 | 40 | 0.9000 | [0.800, 0.975] | **Usable (CI $\ge$ 0.70)** |
| `Tomato___Early_blight` | Tomato | 100 | 40 | 0.8750 | [0.750, 0.975] | **Usable (CI $\ge$ 0.70)** |
| `Tomato___Leaf_Mold` | Tomato | 100 | 40 | 0.9500 | [0.875, 1.000] | **Usable (CI $\ge$ 0.70)** |
| `Tomato___Spider_mites Two-spotted_spider_mite` | Tomato | 100 | 40 | 0.9250 | [0.850, 1.000] | **Usable (CI $\ge$ 0.70)** |

**Key Finding 1:** **19 out of 19 classes (100%) reach usable recall at the 50-group reference cap.** Crucially, every single class maintains its 95% bootstrap lower bound strictly above 0.70 ($CI_{lo} \ge 0.725$), certifying that usable recall is statistically guaranteed under leaf-group sampling.

### 5.3 Core Experiment 2: Nested Caps Progression
Progression across nested training caps ($10 \subset 25 \subset 50$ leaf groups per class) from [`results/core_experiment_2_cap_progression.csv`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/core_experiment_2_cap_progression.csv):

| Class Name | Cap 10 Recall (95% CI) | Cap 25 Recall (95% CI) | Cap 50 Recall (95% CI) | Smallest Cap $\ge 0.70$ |
|---|---|---|---|---|
| `Apple___Apple_scab` | 0.8000 [0.650, 0.900] | 0.9000 [0.800, 0.975] | 0.9500 [0.875, 1.000] | **Cap 10 (20 images)** |
| `Apple___healthy` | 0.8750 [0.725, 1.000] | 0.8500 [0.700, 0.975] | 0.9250 [0.850, 1.000] | **Cap 10 (20 images)** |
| `Blueberry___healthy` | 0.9250 [0.850, 1.000] | 0.9750 [0.925, 1.000] | 0.9750 [0.925, 1.000] | **Cap 10 (20 images)** |
| `Cherry_(including_sour)___healthy` | 1.0000 [1.000, 1.000] | 1.0000 [1.000, 1.000] | 1.0000 [1.000, 1.000] | **Cap 10 (20 images)** |
| `Grape___Black_rot` | 0.7250 [0.575, 0.875] | 0.9250 [0.850, 1.000] | 0.9000 [0.800, 0.975] | **Cap 10 (20 images)** |
| `Grape___Esca_(Black_Measles)` | 0.8750 [0.725, 1.000] | 0.8750 [0.750, 0.975] | 0.9250 [0.800, 1.000] | **Cap 10 (20 images)** |
| `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | 0.9750 [0.925, 1.000] | 0.9750 [0.925, 1.000] | 1.0000 [1.000, 1.000] | **Cap 10 (20 images)** |
| `Orange___Haunglongbing_(Citrus_greening)` | 0.9000 [0.775, 1.000] | 0.9500 [0.850, 1.000] | 0.9500 [0.850, 1.000] | **Cap 10 (20 images)** |
| `Peach___Bacterial_spot` | 0.8500 [0.725, 0.950] | 0.9250 [0.800, 1.000] | 0.9750 [0.925, 1.000] | **Cap 10 (20 images)** |
| `Pepper,_bell___Bacterial_spot` | 0.7750 [0.625, 0.900] | 0.9500 [0.875, 1.000] | 0.8750 [0.749, 0.975] | **Cap 10 (20 images)** |
| `Pepper,_bell___healthy` | 0.8500 [0.725, 0.950] | 0.9500 [0.850, 1.000] | 0.9750 [0.925, 1.000] | **Cap 10 (20 images)** |
| `Potato___Early_blight` | 0.9500 [0.875, 1.000] | 0.9750 [0.925, 1.000] | 0.9750 [0.925, 1.000] | **Cap 10 (20 images)** |
| `Potato___Late_blight` | 0.7500 [0.550, 0.900] | 0.8750 [0.775, 0.950] | 0.8500 [0.725, 0.950] | **Cap 10 (20 images)** |
| `Soybean___healthy` | 0.9500 [0.875, 1.000] | 0.9750 [0.925, 1.000] | 0.9500 [0.875, 1.000] | **Cap 10 (20 images)** |
| `Strawberry___healthy` | 1.0000 [1.000, 1.000] | 1.0000 [1.000, 1.000] | 1.0000 [1.000, 1.000] | **Cap 10 (20 images)** |
| `Tomato___Bacterial_spot` | 0.7500 [0.575, 0.925] | 0.8500 [0.724, 0.950] | 0.9000 [0.800, 0.975] | **Cap 10 (20 images)** |
| `Tomato___Early_blight` | 0.6000 [0.425, 0.775] | 0.8250 [0.650, 0.975] | 0.8750 [0.750, 0.975] | **Cap 25 (50 images)** |
| `Tomato___Leaf_Mold` | 0.8000 [0.650, 0.925] | 1.0000 [1.000, 1.000] | 0.9500 [0.875, 1.000] | **Cap 10 (20 images)** |
| `Tomato___Spider_mites` | 0.8250 [0.700, 0.925] | 0.9000 [0.800, 0.975] | 0.9250 [0.850, 1.000] | **Cap 10 (20 images)** |

**Key Finding 2:** 
- **18 of the 19 classes** cross the $\ge 0.70$ usable recall threshold at **Cap 10** (only 10 leaf groups / 20 images per class).
- Exactly 1 class (*Tomato early blight*) fails to achieve 0.70 at Cap 10 (recall = 0.6000), but successfully crosses the threshold at **Cap 25** (recall = 0.8250).
- By Cap 25 (50 images per class), **100% of the eligible classes** achieve usable recall.

### 5.4 Paired Bootstrap Differences vs. Reference Model
Bootstrap contrasts (1,000 paired draws) from [`results/paired_bootstrap_differences.csv`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/paired_bootstrap_differences.csv):
- **`image_cap10 vs reference_cap50`:** Mean difference = **-0.0900** (95% CI: `[-0.1158, -0.0658]`). Statistically significant reduction in recall ($\Delta = -9.00\%$).
- **`image_cap25 vs reference_cap50`:** Mean difference = **-0.0106** (95% CI: `[-0.0263, +0.0053]`). **Not statistically significant.** Performance at 25 leaf groups is statistically indistinguishable from 50 leaf groups.
- **`image_cap50_cbam vs reference_cap50`:** Mean difference = **+0.0002** (95% CI: `[-0.0132, +0.0132]`). **Not statistically significant.** Attention provides zero measurable benefit over the standard linear head.
- **`profile_cnn vs reference_cap50`:** Mean difference = **-0.2723** (95% CI: `[-0.3092, -0.2355]`). Statistically significant degradation ($\Delta = -27.23\%$).
- **`hsv_lbp_rf_baseline vs reference_cap50`:** Mean difference = **-0.0357** (95% CI: `[-0.0601, -0.0118]`). Statistically significant deficit of $-3.57\%$, establishing that while the classical baseline is strong ($90.53\%$), the transfer-learning CNN retains a small but statistically sound advantage.

---

## 6. Error Analysis

Examination of test confusion matrices reveals clear error patterns across models:
1. **Confusion in the 2-D Image Model:**
   - At Cap 50 (45 total errors / 750 images), misclassifications concentrate in closely related foliar lesions. For example, *Pepper bacterial spot* exhibits mutual confusion with *Tomato bacterial spot* due to homologous necrotic speckling and similar leaf morphology in Solanaceae crops.
   - *Potato late blight* occasionally confuses with *Potato early blight* where concentric ring patterns are less distinct in small image crops.
2. **Failure Modes of the 1-D Profile CNN:**
   - The 1-D profile CNN suffered 248 errors (66.93% accuracy). Collapsing 2-D spatial texture into a horizontal 1-D mean intensity profile discards local spot patterns, lesion margins, and fine texture. Classes defined primarily by small necrotic lesions (*Grape black rot* recall 0.2500, *Potato late blight* recall 0.2500, *Pepper bacterial spot* recall 0.4250) failed severely.
3. **Robustness of the Classical Baseline:**
   - The HSV+LBP Random Forest achieved 90.53% accuracy with 71 errors. The combination of color distribution (HSV 512-D) and local micro-texture (LBP 10-D) provides substantial discriminative power, failing primarily on classes requiring higher-level structural context.

---

## 7. Runtime Reconciliation and Budget Audit

All compute stages were executed on a single CPU host (Intel Core i5-1235U, 12 threads, 7.42 GB RAM). Annex D0 establishes an upper budget of 24.0 elapsed hours for the entire required programme.

| Stage | Character | Measured Wall Time | Aggregate CPU Time | Details / Verification Source |
|---|---|---|---|---|
| **Data Acquisition** | Sunk / External | ≈ 1 h (3,600 s) *est.* | N/A | Sparse git clone of `raw/color` (815 MiB transferred). |
| **Preprocessing & Splits** | Measured Pre-train | 26.0 s | 32.1 s | Split ID generation + RF training feature extraction. |
| **Reference Run (Cap 50)** | Measured Fit | 513.3 s | 3,180.7 s | 21 epochs early-stopped; peak RSS 616.6 MB. |
| **Cap 10 Image Fit** | Measured Fit | 330.5 s | 1,737.9 s | 30 epochs completed; peak RSS 643.0 MB. |
| **Cap 25 Image Fit** | Measured Fit | 527.4 s | 2,574.0 s | 30 epochs completed; peak RSS 773.4 MB. |
| **Cap 50 CBAM Attention Fit** | Measured Fit | 509.5 s | 2,648.2 s | 18 epochs early-stopped; peak RSS 783.8 MB. |
| **1-D Profile CNN Fit** | Measured Fit | 65.1 s | 119.2 s | 18 epochs early-stopped; peak RSS 379.3 MB. |
| **Classical RF Baseline Fit** | Measured Fit | 7.9 s | 15.2 s | 200 trees, 3 depths evaluated on validation. |
| **Superseded Historical Fits** | Measured Historical | 16.8 s | 22.0 s | Windows probe (0.3 s) + audit RF reruns (16.5 s). |
| **Scored Test Inference (7 models)** | Measured Test | 25.7 s | 58.4 s | 750 images evaluated across all 7 conditions. |
| **1,000-Draw Test Bootstrap** | Measured Post-eval | 1.4 s | 1.4 s | 1,000 draws over 375 leaf groups (733 draws/s). |
| **Total Measured Compute** | **All Experimental** | **2,023.6 s (33.7 min)** | **10,489.1 s (2.91 h)** | **0.562 elapsed hours $\ll$ 24.0 h budget (2.3% used).** |

*Reconciliation Note:* Earlier reports cited projected totals of 1,485 s or 1,517 s when Cap 10, Cap 25, and CBAM were unexecuted estimates. The actual total measured wall-clock execution time across all completed training runs, inference passes, and bootstrap evaluations is **2,023.6 seconds (0.562 hours)**.

---

## 8. Limitations

1. **Laboratory Setting vs. In-Field Imaging:** The PlantVillage dataset features leaves excised and photographed against uniform laboratory backgrounds under controlled illumination. While the leaf-group-disjoint split eliminates specimen leakage, it does not assess resilience to cluttered agricultural field backgrounds, leaf occlusions, or complex canopy illumination.
2. **Exclusion of Unmapped Classes:** Card B3 intentionally restricts analysis to 19 supported classes with verified physical leaf maps. Findings cannot be generalized to the 19 excluded classes or to other crop cultivars not represented in the leaf grouping.
3. **Single-Seed Evaluation:** In compliance with Annex D0, neural architectures were evaluated under fixed seed 22. While bootstrap intervals capture leaf-group sampling variance on test, they do not encompass weight initialization stochasticity (mitigated by freezing the backbone).

---

## 9. Conclusion

This study provides rigorous, leak-free benchmarks for leaf disease classification under physical specimen constraints. The experimental findings answer both research questions definitively:
1. **All 19 eligible classes reach usable recall ($\ge 0.70$)** at the 50 leaf-group reference cap, with bootstrap confidence intervals guaranteeing usable performance across every class.
2. **Data efficiency is remarkably high:** 18 out of 19 classes cross usable recall with only 10 leaf groups (20 images per class), and all 19 cross by 25 leaf groups (50 images per class). Paired bootstrap testing confirms that scaling from 25 to 50 groups provides no statistically significant benefit ($\Delta = +1.06\%$, $p > 0.05$).
3. **Representation hierarchy:** The 2-D transfer-learning CNN achieves the best performance ($94.00\%$), but the classical HSV+LBP baseline remains highly competitive ($90.53\%$). The 1-D profile representation loses critical spatial texture ($66.93\%$), and neither CBAM attention nor probability fusion provides meaningful gains over the reference CNN.

---

## 10. Team Contributions

In accordance with course guidelines, all team members participated across the lifecycle, with individual component leadership and cross-review:
- **P. Lokesh (bl.sc.u4aie24034 / u4aie24034):** Led data acquisition, split reproduction and partition integrity verification, dataset manifest creation, pre-evaluation methodology lock records, and final documentation reconciliation. Reviewed model training scripts.
- **R. Deekith (bl.sc.u4aie24059 / u4aie24059):** Led exploratory data analysis (EDA), implementation of the HSV + LBP feature extraction pipeline, Random Forest depth selection experiments, and error analysis. Reviewed profile CNN implementation.
- **K. Ravi (bl.sc.u4aie24062 / u4aie24062):** Led implementation of the PyTorch MobileNetV2 reference training pipeline, CBAM attention module integration, 1-D profile CNN architecture, and the 1,000-draw leaf-group bootstrap sampling procedure. Reviewed split protocols.

---

## 11. Reproducibility Appendix

### 11.1 Execution Environment
- **Operating System:** Linux (Fedora 44 / kernel `6.19.10-300.fc44.x86_64`)
- **Python Version:** 3.14.3
- **Core Libraries:** `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `numpy==2.2.6`, `scikit-learn==1.7.0`, `Pillow==12.3.0`, `python-docx==1.2.0`
- **Hardware:** Intel Core i5-1235U (12 threads, 10 cores: 2 P-cores, 8 E-cores), 7.42 GiB RAM, CPU-only (no GPU used or expected).
- **Historical Dev Environment:** Windows 10, Python 3.11.9, `torch==2.14.0+cpu` (used during preliminary Week-1 probe).

### 11.2 Pinned File Checksums
- `PlantVillage_color_split.csv`: `dfca1873a915eb5d3ce6bc3115922afdebd0ff172cddb0a0d65c96680aa813fe`
- `reference_best_ckpt.pt`: `11c863712f239e0dc45f37174839d9e5f5cb8eff467bf32378cdd3965e3024f5`
- `image_cap10_best_ckpt.pt`: `49cb59dcb31b2521b07add1e569d29079cce05666ac7ada2287762be9854476e`
- `image_cap25_best_ckpt.pt`: `839f0249840cb2e36a0b575b54d21748cc1552be8742e92f0d8e4a4472f26346`
- `image_cap50_cbam_best_ckpt.pt`: `c32a3f0a48f427e3ae309897a1453fc8ce60920c3bb85920b9eaa86e796114c6`
- `profile_cnn_best_ckpt.pt`: `9a5e917fa51043586dbb39428f93d63ffecca9acebb332d1f35bc802a5cec50b`

---

## 12. References

[1] Hughes, D.P. & Salathé, M. (2015). An open access repository of images for identification of plant diseases. *arXiv:1511.08060*.  
[2] Mohanty, S.P., Hughes, D.P. & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419. doi:10.3389/fpls.2016.01419.  
[3] Woo, S., Park, J., Lee, J.-Y. & Kweon, I.S. (2018). CBAM: Convolutional block attention module. In *Proc. European Conference on Computer Vision (ECCV)*, 3–19.  
[4] Howard, A. et al. (2017). MobileNets: Efficient convolutional neural networks for mobile vision applications. *arXiv:1704.04861*.  
[5] Sandler, M., Howard, A., Zhu, M., Zhmoginov, A. & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. In *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 4510–4520.  
[6] Brahimi, M., Boukhalfa, K. & Moussaoui, A. (2017). Deep learning for plant diseases: detection and saliency map visualisation. In *Human-Computer Interaction and Knowledge Discovery*, 93–101. Springer.  
[7] Ferentinos, K.P. (2018). Deep learning models for plant disease detection and diagnosis. *Computers and Electronics in Agriculture*, 145, 311–318.  
[8] Tm, P., Pranathi, A., SaiAshritha, K., Chittireddy, N.B. & Pooja, R. (2018). Tomato leaf disease detection using convolutional neural networks. In *Proc. International Conference on Advances in Computing, Communications and Informatics (ICACCI)*, 1–6.  
[9] Sun, J., Tan, W., Mao, H., Wu, X., Chen, Y. & Wang, L. (2020). Identification of green apple defect based on cross-entropy thresholding and deep learning. *IEEE Access*, 8, 33679–33688.  
[10] Chollet, F. (2018). *Deep Learning with Python*. Manning Publications.  
[11] Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.  
[12] Ojala, T., Pietikäinen, M. & Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 24(7), 971–987.  
[13] Cheng, X., Zhang, Y., Chen, Y., Wu, Y. & Yue, Y. (2020). Pest and disease identification of several crops using different image processing techniques. *Journal of Physics: Conference Series*, 1651, 012074.
