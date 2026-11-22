# Phase 3 — Pre-Evaluation Methodology Lock Record

**Card:** B3 (Team 15, 22AIE304)  
**Timestamp:** 2026-11-22T04:45:00Z / 2026-11-22T10:15:00+05:30  
**Lock Type:** Pre-Test Evaluation Methodology and Model Freeze  

---

## 1. Locked Universe & Data Splits
- **Eligible Classes:** Fixed 19 classes per Annex D2 (excluding 13 unmapped/fallback classes and 6 classes with $<50$ real leaf groups).
- **Split Partitions:** Issued frozen split `PlantVillage_color_split.csv` (`dfca1873...13fe`) and accepted cap splits `T15_B3_cap*.csv`.
- **Validation Partition:** 746 images / 373 leaf groups (fixed across all caps).
- **Test Partition:** 750 images / 375 leaf groups (fixed across all caps).
- **Random Seed:** Pinned to `22` for all algorithms.

---

## 2. Locked Model Checkpoints & Validation Metrics
| Condition | Architecture | Checkpoint Path | SHA-256 Digest | Val Acc | Val Macro-F1 |
|---|---|---|---|---|---|
| `reference_cap50` | MobileNetV2 linear head | `results/reference_best_ckpt.pt` | `11c863712f239e0dc45f37174839d9e5f5cb8eff467bf32378cdd3965e3024f5` | 0.9316 | 0.9311 |
| `image_cap10` | MobileNetV2 linear head | `results/image_cap10_best_ckpt.pt` | `49cb59dcb31b2521b07add1e569d29079cce05666ac7ada2287762be9854476e` | 0.8204 | 0.8186 |
| `image_cap25` | MobileNetV2 linear head | `results/image_cap25_best_ckpt.pt` | `839f0249840cb2e36a0b575b54d21748cc1552be8742e92f0d8e4a4472f26346` | 0.9182 | 0.9171 |
| `image_cap50_cbam` | MobileNetV2 + CBAM | `results/image_cap50_cbam_best_ckpt.pt` | `c32a3f0a48f427e3ae309897a1453fc8ce60920c3bb85920b9eaa86e796114c6` | 0.9249 | 0.9240 |
| `profile_cnn` | 1-D Profile CNN (130k params) | `results/profile_cnn_best_ckpt.pt` | `9a5e917fa51043586dbb39428f93d63ffecca9acebb332d1f35bc802a5cec50b` | 0.7064 | 0.7058 |
| `hsv_lbp_rf_baseline` | HSV+LBP RF (200 trees) | Fitted sklearn model | N/A (unrestricted depth selected on val macro-F1) | 0.9102 | 0.9080 |
| `fusion_w0` | Two-model fusion | N/A (probability combination) | Selected $w=0.0$ on val macro-F1 | 0.9316 | 0.9311 |

---

## 3. Mandatory Preconditions Certification
1. All training runs and development fits are complete.
2. All hyperparameter choices, architectures, stopping limits, and weights are locked.
3. Test-set isolation is fully intact: no test labels or scores were accessed prior to this record.
4. Final evaluation is scheduled to evaluate all locked conditions strictly once on the 750-image test set.
