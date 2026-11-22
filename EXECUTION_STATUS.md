# EXECUTION_STATUS.md — Team 15, Card B3

**Latest Snapshot:** 22 November 2026 (Phases 1–5 Complete; Final Controlled Test Evaluation & Preliminary Submission Verified).  
**Historical Snapshot (2 November 2026 checkpoint):** Preserved below in §Historical Record and in `backups/EXECUTION_STATUS_pre_test.md`.

---

## 1. Current Phase Execution Status (22 November 2026)

| Phase | Description | Status | Authoritative Output Artifacts |
|---|---|---|---|
| **Phase 1** | Repository & Protocol Audit | ✅ DONE | `PROJECT_AUDIT.md`, `INDEPENDENT_VERIFICATION_REPORT.md` |
| **Phase 2** | Pre-freeze Readiness & Intermediate Fits | ✅ DONE | `results/experiment_log.csv`, `results/model_comparison.csv`, `T15_B3_ReadinessNote.docx`, `T15_B3_Proposal.docx` |
| **Phase 3** | Pre-Evaluation Methodology Lock & Test-Set Isolation | ✅ DONE | `results/pre_evaluation_lock_record.json`, `results/pre_evaluation_lock_record.md` |
| **Phase 4** | Controlled Final Test Evaluation & Bootstrap | ✅ DONE | `results/final_test_evaluation.json`, `results/test_metrics_comparison.csv`, `results/core_experiment_1_recall_support.csv`, `results/core_experiment_2_cap_progression.csv`, `results/paired_bootstrap_differences.csv`, `results/*_test_predictions.npz`, `results/*_test_confusion_matrix.png` |
| **Phase 5** | Final Documentation, Run Log, and PDF Generation | ✅ DONE | `Team15_B3_Final_Report.md`, `Team15_B3_Final_Report.docx`, `Team15_B3_Final_Report.pdf` (6 pages verified), `T15_B3_runlog.csv` (15 entries) |

---

## 2. All 5 Required Neural Fits + Baselines (Completed & Measured)

| Model Condition | Training Scope | Epochs / Stopping | Wall Time | Trainable Params | Val Macro-F1 | Test Acc | Test Macro-F1 | Test Macro-Rec |
|---|---|---|---|---|---|---|---|---|
| **MobileNetV2 Ref (Cap 50)** | Cap 50 (1899 img) | 21 ep (early-stopped) | 513.3 s | 24,339 | 0.9311 | **0.9400** | **0.9406** | **0.9408** |
| **MobileNetV2 Cap 10** | Cap 10 (380 img) | 30 ep completed | 330.5 s | 24,339 | 0.8186 | 0.8493 | 0.8504 | 0.8513 |
| **MobileNetV2 Cap 25** | Cap 25 (949 img) | 30 ep completed | 527.4 s | 24,339 | 0.9171 | 0.9293 | 0.9302 | 0.9303 |
| **MobileNetV2 Cap 50 + CBAM** | Cap 50 (1899 img) | 18 ep (early-stopped) | 509.5 s | 229,237 | 0.9240 | **0.9400** | **0.9405** | **0.9408** |
| **1-D Profile CNN** | Cap 50 (1899 img) | 18 ep (early-stopped) | 65.1 s | 130,323 | 0.7058 | 0.6693 | 0.6605 | 0.6693 |
| **HSV + LBP Random Forest** | Cap 50 (1899 img) | depth=unrestricted | 7.9 s | Classical | 0.9080 | 0.9053 | 0.9049 | 0.9053 |
| **Two-Model Fusion (w=0.0)** | Post-hoc combination | $w=0.0$ val-locked | 0.001 s | Combined | 0.9311 | **0.9400** | **0.9406** | **0.9408** |

---

## 3. Core Experiments Summary

- **Core Experiment 1 (Usable recall $\ge 0.70$ at Cap 50):**  
  **19/19 classes (100%) reach usable recall.** 1,000-draw leaf-group bootstrap confirms every class lower bound $CI_{lo} \ge 0.725$.
- **Core Experiment 2 (Nested cap progression):**  
  **18/19 classes** cross $\ge 0.70$ at **Cap 10** (20 images/class). Exactly 1 class (*Tomato early blight*, recall $0.6000$) requires **Cap 25** (recall $0.8250$). By Cap 25, **100% of classes** cross the threshold.
- **Paired Bootstrap Differences:**  
  Cap 25 vs Cap 50 ($\Delta = -1.06\%$, 95% CI `[-0.0263, +0.0053]`, not significant).  
  CBAM vs Reference ($\Delta = +0.02\%$, 95% CI `[-0.0132, +0.0132]`, not significant).  
  Profile vs Reference ($\Delta = -27.23\%$, significant drop).  
  RF vs Reference ($\Delta = -3.57\%$, significant drop).

---

## 4. Historical Record (Preserved from 2 November 2026 Snapshot)

*Prior to the post-lock test evaluation, the project was in a frozen state ahead of the 4 Nov checkpoint with test scoring deferred. The historical state is archived in `backups/EXECUTION_STATUS_pre_test.md`.*
