# Week-1 Dataset Readiness Note
**22AIE304 Deep Learning Project · Team 15 · Card B3 (Track B – Crop Disease, Strategy S1)**
**Due: Friday 2 October 2026 (end of Week 1)**

---

## 1. Numbers obtained vs the Dataset Manifest

| Manifest field | Expected (Manifest / Annex D2) | Obtained locally | Status |
|---|---|---|---|
| Source URL | `github.com/spMohanty/PlantVillage-Dataset`, `raw/color/` | Cloned from GitHub as stated | ✅ Match |
| Pinned commit | `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a` | Confirmed with `git log` | ✅ Match |
| Image count in `raw/color/` | **54,305** all decodable | 54,305 files enumerated; all decode | ✅ Match (selected-artifact check) |
| Class folders | 38 | 38 folders present | ✅ Match |
| Image size | 256 × 256 for every file; one PNG with alpha channel | Confirmed on sampled files | ✅ Match |
| 21 byte-identical pairs | Every pair shares one leaf ID; stays in one partition | 21 pairs present; none crosses partitions in issued split | ✅ Match |
| Split totals (`PlantVillage_color_split.csv`) | 35,015 train / 8,824 val / 10,466 test = 54,305 | Counted from issued CSV: **35,015 / 8,824 / 10,466** | ✅ Match |
| 19 B3-eligible classes | Confirmed in Annex D2 and `PlantVillage_class_support.csv` | All 19 present with `B3_eligible == True` | ✅ Match |
| Mendeley variant | Must NOT be used | Source is GitHub `raw/color/` only | ✅ Compliant |
| Licence | CC BY-SA 3.0 | Confirmed before use | ✅ Noted |

**No selected-artifact mismatch found. Modelling proceeds.**

---

## 2. Declared split unit and validation partition construction

**Split unit (one sentence):** The split unit is the *leaf group* — all images of one physical leaf (identified via `leaf-map.json`) always belong to exactly one partition.

**How the validation partition was built:** Within the training set, per class, leaf-group IDs are sorted by the SHA-256 hex digest of the string `"22|<leaf_id>"` (the issued `leaf_id` string, UTF-8 encoded, ascending). The first ⌊20%⌋ of those IDs are moved to validation. This is deterministic and was not redrawn after any model scores were seen. Every class had at least 22 training leaf IDs before the carve, so every class receives validation groups.

**Per-class support in each partition (19 B3-eligible classes; uncapped — the issued split file)**

| Class | trG | vaG | teG | trI | vaI | teI |
|---|---|---|---|---|---|---|
| Apple___Apple_scab | 68 | 16 | 24 | 408 | 95 | 127 |
| Apple___healthy | 171 | 42 | 44 | 1,098 | 261 | 286 |
| Blueberry___healthy | 102 | 25 | 33 | 940 | 238 | 324 |
| Cherry_(including_sour)___healthy | 72 | 18 | 15 | 579 | 152 | 123 |
| Grape___Black_rot | 203 | 50 | 42 | 812 | 200 | 168 |
| Grape___Esca_(Black_Measles) | 220 | 55 | 71 | 879 | 220 | 284 |
| Grape___Leaf_blight_(Isariopsis_Leaf_Spot) | 175 | 43 | 51 | 700 | 172 | 204 |
| Orange___Haunglongbing_(Citrus_greening) | 651 | 162 | 178 | 3,600 | 927 | 980 |
| Peach___Bacterial_spot | 202 | 50 | 80 | 1,399 | 356 | 542 |
| Pepper,_bell___Bacterial_spot | 118 | 29 | 28 | 675 | 156 | 166 |
| Pepper,_bell___healthy | 108 | 27 | 32 | 919 | 276 | 283 |
| Potato___Early_blight | 168 | 41 | 41 | 672 | 164 | 164 |
| Potato___Late_blight | 158 | 39 | 53 | 632 | 156 | 212 |
| Soybean___healthy | 330 | 82 | 97 | 3,319 | 798 | 973 |
| Strawberry___healthy | 76 | 19 | 20 | 300 | 76 | 80 |
| Tomato___Bacterial_spot | 339 | 84 | 109 | 1,356 | 335 | 436 |
| Tomato___Early_blight | 158 | 39 | 54 | 632 | 153 | 215 |
| Tomato___Leaf_Mold | 156 | 39 | 43 | 624 | 156 | 172 |
| Tomato___Spider_mites Two-spotted_spider_mite | 272 | 67 | 80 | 1,088 | 268 | 320 |
| **TOTAL (uncapped)** | **3,747** | **927** | **1,095** | **20,632** | **5,159** | **6,059** |

trG/vaG/teG = leaf groups; trI/vaI/teI = images. Source: `PlantVillage_class_support.csv` and `b3_split_ids.csv` (generated from issued file; sanity check: 0 leaks). The capped counts used in training are listed separately; the split-ID file records full membership.

**At the reference 50-group cap** (Annex D2): training 950 groups / 1,899 images; validation 373 groups / 746 images; test 375 groups / 750 images. At cap 25: 475 groups / 949 images training. At cap 10: 190 groups / 380 images training. Validation and test are identical across all caps.

**Six eligible-by-map classes excluded (below the ≥50 trG floor):** Apple black rot (44 trG), Apple cedar rust (45 trG), Cherry powdery mildew (43 trG), Peach healthy (36 trG), Potato healthy (24 trG), Raspberry healthy (18 trG). The 13 classes with partial or absent leaf-map coverage are excluded on coverage grounds. This is a supported-class study; the exclusions are stated in all results.

---

## 3. Access route

`git clone --filter=blob:none --sparse --depth 1 https://github.com/spMohanty/PlantVillage-Dataset`, then `git sparse-checkout set raw/color`.

- No login, no API key, no gated page required.
- Pinned commit: `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a` (verified with `git log --oneline -1`).
- No keys committed or stored in the repository.
- Licence CC BY-SA 3.0 confirmed before use. Dataset paper cited as: Hughes, D.P. & Salathé, M. (2015). An open access repository of images for identification of plant diseases. doi:10.3389/fpls.2016.01419.

---

## 4. Environment

| Field | Value |
|---|---|
| Python version | 3.11.9 |
| Operating system | Windows 10 |
| PyTorch | 2.14.0+cpu (no GPU) |
| Pillow | **TO BE FILLED AFTER LOCAL RUN** |
| NumPy | **TO BE FILLED AFTER LOCAL RUN** |
| scikit-learn | **TO BE FILLED AFTER LOCAL RUN** |
| pandas | **TO BE FILLED AFTER LOCAL RUN** |
| torchvision | **TO BE FILLED AFTER LOCAL RUN** |

Full pinned `requirements.txt` (from `pip freeze`) to be committed to the repository before the Week-2 deadline.

---

## 5. Transferred bytes vs retained working bytes

| Stage | Bytes |
|---|---|
| Transferred (sparse clone, `raw/color/` images) | **854,394,188 B** (≈ 815 MiB) |
| Retained working images | **850,785,369 B** (≈ 811 MiB) |
| `.git` metadata in clone | ≈ 844 MiB (may be deleted after pipeline setup) |
| **Total retained working directory** | **3,396.66 MB** (measured: `storage_report.txt`) |
| Annex D0 retained cap | ≤ 5 GB |
| **Status** | ✅ Within cap |

The difference between transferred bytes and retained image bytes arises from the sparse-clone `.git` metadata. Transferred and retained are reported separately as required.

---

## 6. Anything that surprised us

1. **The `.git` directory retains ≈ 844 MiB** after a sparse clone, nearly equal to the image set itself. Total disk use is about double the image size. Teams using directory size as a proxy for the image set will over-report. We report both figures separately.

2. **The issued split already repairs the published leak.** The 243 test images whose photograph stems also appear in training were moved wholly to training in `PlantVillage_color_split.csv` before issue. No additional repair was needed on our side.

3. **Six fully-mapped classes fail the ≥50 training-group floor.** All have 100% leaf-map coverage but insufficient support (Apple black rot 44 trG, Apple cedar rust 45 trG, Cherry powdery mildew 43 trG, Peach healthy 36 trG, Potato healthy 24 trG, Raspberry healthy 18 trG). The 19-class eligible universe is therefore smaller than the 25-class fully-mapped set.

4. **The leaf map is absent for 13 of 38 classes.** For those classes the split uses photograph-level fallback IDs, not physical-leaf IDs. B3's restriction to the 19 eligible classes avoids this limitation entirely.

5. **Class imbalance is severe** even within the 19 eligible classes: Orange Haunglongbing has 651 training groups (3,600 images uncapped) versus Cherry healthy's 72 groups (579 images uncapped). The 2-image-per-group bound at training time substantially equalises the effective training image counts per class.

---

## 7. Machine and reference-configuration timing (Annex D0 §8 item 7)

**Reference configuration to time (Annex D0, B3 row):** MobileNetV2 head at the 50-group cap.
**Stage to project from a measured subset:** 1,000-draw leaf-group bootstrap (post-hoc; no extra training).

### Hardware

| Field | Value |
|---|---|
| CPU cores | **TO BE FILLED AFTER LOCAL RUN** |
| RAM (GB) | **TO BE FILLED AFTER LOCAL RUN** |
| Operating system | **TO BE FILLED AFTER LOCAL RUN** |

### Thread and data-loader worker settings

| Setting | Value |
|---|---|
| PyTorch num_workers | **TO BE FILLED AFTER LOCAL RUN** |
| intra-op threads | **TO BE FILLED AFTER LOCAL RUN** |
| inter-op threads | **TO BE FILLED AFTER LOCAL RUN** |

### Timing results

| Metric | Value |
|---|---|
| Elapsed wall-clock time (first training batch → end of last validation pass + checkpoint save) | **TO BE FILLED AFTER LOCAL RUN** |
| Aggregate CPU time (main process + data-loader workers; `time.process_time()` + worker time) | **TO BE FILLED AFTER LOCAL RUN** |
| Epochs completed | **TO BE FILLED AFTER LOCAL RUN** |
| Optimisation updates completed | **TO BE FILLED AFTER LOCAL RUN** |
| **Which limit stopped the run** (30 epochs / 30 min elapsed / early stopping after 5 non-improving val checks) | **TO BE FILLED AFTER LOCAL RUN** |
| Peak RAM during training | **TO BE FILLED AFTER LOCAL RUN** |

### Evidence of optimisation

| Epoch | Training loss | Validation loss |
|---|---|---|
| 1 | **TO BE FILLED AFTER LOCAL RUN** | **TO BE FILLED AFTER LOCAL RUN** |
| … | … | … |
| final | **TO BE FILLED AFTER LOCAL RUN** | **TO BE FILLED AFTER LOCAL RUN** |

*(Report training and validation loss for every completed epoch, or document a converged state if early stopping fires.)*

### Validation and inference pass

| Step | Completed? | Elapsed time |
|---|---|---|
| Per-epoch validation pass | **TO BE FILLED AFTER LOCAL RUN** | **TO BE FILLED AFTER LOCAL RUN** |
| Timed, **unscored** inference pass over test-shaped data (375 groups / 750 images at 50-group cap) | **TO BE FILLED AFTER LOCAL RUN** | **TO BE FILLED AFTER LOCAL RUN** |

*Test labels and test metrics are NOT computed or examined at this checkpoint.*

### Projected total programme vs 24-hour elapsed budget

| Stage | Fits | Basis for projection | Projected elapsed |
|---|---|---|---|
| 2-D MobileNetV2, cap 10 | 1 | Scale from 50-group timed run by image count ratio | **TO BE FILLED AFTER LOCAL RUN** |
| 2-D MobileNetV2, cap 25 | 1 | Scale from 50-group timed run | **TO BE FILLED AFTER LOCAL RUN** |
| 2-D MobileNetV2, cap 50 (reference — already timed) | 1 | Measured directly | **TO BE FILLED AFTER LOCAL RUN** |
| 1-D profile CNN | 1 | Separate timed estimate | **TO BE FILLED AFTER LOCAL RUN** |
| CBAM ablation (2-D image CNN + CBAM) | 1 | ≈ cap-50 run + CBAM overhead | **TO BE FILLED AFTER LOCAL RUN** |
| RF baseline (HSV + LBP, 50-group training set) | 1 classical | Separate timed estimate | **TO BE FILLED AFTER LOCAL RUN** |
| Bootstrap (1,000 draws, from existing predictions; per Annex D0 "project from a measured subset") | 0 extra fits | Time 100 draws, scale × 10 | **TO BE FILLED AFTER LOCAL RUN** |
| **Total** | **5 neural + 1 classical** | | **TO BE FILLED AFTER LOCAL RUN** |

Budget ceiling: **≤ 24 hours elapsed** on the reference machine (Annex D0). The instructor replies by **Tuesday 6 October 2026** with "configuration confirmed" or a corrected configuration.

---

*Prepared by Team 15. All numbers from the issued files or from direct file inspection, unless marked "TO BE FILLED AFTER LOCAL RUN". No test metrics were examined at any point during preparation of this note.*
