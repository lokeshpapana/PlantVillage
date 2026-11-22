# FINAL_DELIVERABLES.md — Team 15, Card B3

**Course:** 22AIE304 Deep Learning (Rev D1)  
**Deliverables Register:** Phases 1–5 Complete (Preliminary Submission & Verification)  
**Historical Pre-Test Snapshot:** Preserved in `backups/FINAL_DELIVERABLES_pre_test.md`.

---

## 1. Primary Reports and Deliverables

| Deliverable | Path | Format & Details | Status |
|---|---|---|---|
| **Official Final Report (PDF)** | [`Team15_B3_Final_Report.pdf`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/Team15_B3_Final_Report.pdf) | PDF (exactly 6 pages, verified with `pdfinfo`) | ✅ COMPLETE |
| **Official Final Report (DOCX)** | [`Team15_B3_Final_Report.docx`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/Team15_B3_Final_Report.docx) | Editable source document with embedded tables and figures | ✅ COMPLETE |
| **Official Final Report (Markdown)** | [`Team15_B3_Final_Report.md`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/Team15_B3_Final_Report.md) | Full text markdown with 13 references, results, and appendix | ✅ COMPLETE |
| **Official Master Run Log** | [`T15_B3_runlog.csv`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/T15_B3_runlog.csv) | Unified schema covering all 15 historical, training, and test runs | ✅ COMPLETE |
| **Execution Status Summary** | [`EXECUTION_STATUS.md`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/EXECUTION_STATUS.md) | Multi-phase status tracker | ✅ COMPLETE |
| **Project Audit Report** | [`PROJECT_AUDIT.md`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/PROJECT_AUDIT.md) | Phase 1 repository and hardware audit | ✅ COMPLETE |
| **Independent Verification Report** | [`INDEPENDENT_VERIFICATION_REPORT.md`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/INDEPENDENT_VERIFICATION_REPORT.md) | Phase 2 compliance audit | ✅ COMPLETE |
| **Pre-Evaluation Lock Record (JSON)** | [`results/pre_evaluation_lock_record.json`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/pre_evaluation_lock_record.json) | Phase 3 methodology and checkpoint freeze record | ✅ COMPLETE |
| **Pre-Evaluation Lock Record (MD)** | [`results/pre_evaluation_lock_record.md`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/pre_evaluation_lock_record.md) | Phase 3 methodology and checkpoint freeze record (readable) | ✅ COMPLETE |

---

## 2. Experimental Test Results & Evaluation Artifacts

| Deliverable | Path | Description |
|---|---|---|
| Master Test Evaluation JSON | [`results/final_test_evaluation.json`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/final_test_evaluation.json) | Full metrics, confusion matrices, and bootstrap results |
| Test Comparison Table | [`results/test_metrics_comparison.csv`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/test_metrics_comparison.csv) | Macro metrics and inference timings across all 7 models |
| Core Experiment 1 CSV | [`results/core_experiment_1_recall_support.csv`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/core_experiment_1_recall_support.csv) | Per-class recall vs support with 95% bootstrap CIs |
| Core Experiment 2 CSV | [`results/core_experiment_2_cap_progression.csv`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/core_experiment_2_cap_progression.csv) | Nested caps (10, 25, 50) progression and threshold analysis |
| Paired Differences CSV | [`results/paired_bootstrap_differences.csv`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/paired_bootstrap_differences.csv) | 1,000-draw bootstrap contrasts against Reference Cap 50 |
| Bootstrap Intervals CSV | [`results/test_bootstrap_intervals.csv`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/test_bootstrap_intervals.csv) | 1,000-draw percentile intervals for all models |
| Dedicated Test Run Log | [`results/test_experiment_log.csv`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/test_experiment_log.csv) | Test scoring execution parameters and SHA-256 hashes |
| Master Experiment Log | [`results/experiment_log.csv`](file:///home/lokeshpapapa/Downloads/new/Release_Bundle_RevD1/results/experiment_log.csv) | Training and evaluation log with `test_scored` column |

---

## 3. Verified Model Checkpoints (`results/`)

- `results/reference_best_ckpt.pt` (SHA-256: `11c863712f239e0dc45f37174839d9e5f5cb8eff467bf32378cdd3965e3024f5`)
- `results/image_cap10_best_ckpt.pt` (SHA-256: `49cb59dcb31b2521b07add1e569d29079cce05666ac7ada2287762be9854476e`)
- `results/image_cap25_best_ckpt.pt` (SHA-256: `839f0249840cb2e36a0b575b54d21748cc1552be8742e92f0d8e4a4472f26346`)
- `results/image_cap50_cbam_best_ckpt.pt` (SHA-256: `c32a3f0a48f427e3ae309897a1453fc8ce60920c3bb85920b9eaa86e796114c6`)
- `results/profile_cnn_best_ckpt.pt` (SHA-256: `9a5e917fa51043586dbb39428f93d63ffecca9acebb332d1f35bc802a5cec50b`)

---

## 4. Test Predictions and Confusion Matrices

- Predictions: `results/{reference_cap50,image_cap10,image_cap25,image_cap50_cbam,profile_cnn,hsv_lbp_rf_baseline,fusion_w0}_test_predictions.npz`
- Individual Metrics: `results/*_test_metrics.json`
- Confusion Matrices: `results/*_test_confusion_matrix.png`
