# Split-ID Files — Team 15, Card B3
**Machine-readable leaf-group membership for the 19 B3-eligible classes**

---

## Files

| File | Description |
|---|---|
| `b3_split_ids.csv` | All rows from `PlantVillage_color_split.csv` for the 19 B3-eligible classes (31,850 rows; columns: `path, class, leaf_id, leaf_source, published_split, moved_crossing_stem, partition`) |
| `b3_split_summary.csv` | Per-class × partition leaf-group and image counts (57 rows: 19 classes × 3 partitions) |
| `b3_generate_split.py` | Script that produces both files deterministically from the issued split CSV |

---

## Sanity check result

Script output (run 11 October 2026):
```
Leaks found: 0
Sanity check passed: no leaf group appears in two partitions.
```

**No leaf group crosses partition boundaries.** The issued split is intact.

---

## Uncapped split totals (from `b3_split_ids.csv`)

| Partition | Leaf groups | Images |
|---|---|---|
| train | 3,747 | 20,632 |
| val | 927 | 5,159 |
| test | 1,095 | 6,059 |

These are the complete membership for the 19 eligible classes. The per-class detail is in `b3_split_summary.csv`.

---

## Capped counts used in training (Annex D2)

The split-ID file records full membership. The caps below are applied at **runtime** by the data loader:
- First 10 / 25 / 50 training groups per class in SHA-256 hash order (`"22|<leaf_id>"`, ascending)
- First 2 images per selected group in ascending `path` order
- Validation and test: up to 20 groups per class; same 2-image bound

| Cap | Training groups | Training images | Val groups | Val images | Test groups | Test images |
|---|---|---|---|---|---|---|
| 10 | 190 | 380 | 373 | 746 | 375 | 750 |
| 25 | 475 | 949 | 373 | 746 | 375 | 750 |
| **50 (reference)** | **950** | **1,899** | **373** | **746** | **375** | **750** |

Numbers verified against Annex D2 (exact match). Validation and test are identical across all caps.

---

## Per-class summary (from `b3_split_summary.csv`)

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
| **TOTAL** | **3,747** | **927** | **1,095** | **20,632** | **5,159** | **6,059** |

All 19 classes have `leaf_source == "mapped"` (leaf-map coverage ≥ 99%); no `fallback_` IDs appear in the B3 subset.

---

## How to regenerate

```
python b3_generate_split.py
```

Input: `Release_Bundle_RevD1/TrackB/PlantVillage_color_split.csv` (issued file; SHA-256 `dfca1873…13fe`)
Outputs: `b3_split_ids.csv`, `b3_split_summary.csv`

The issued file governs. If your run of `b3_generate_split.py` produces different totals, report the discrepancy and use the issued file.
