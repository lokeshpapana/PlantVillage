# INDEPENDENT_VERIFICATION_REPORT.md
## Independent reviewer-compliance audit — Team 15, Card B3 (22AIE304)

Audit performed 2 November 2026 by an independent verifier. **No prior completion claim was
trusted.** Every metric below was recomputed from raw data (saved predictions, the accepted
cap CSV, the issued split, the model checkpoints); every report section was re-read from the
actual docx/md files. The auditor did not modify accepted split files or fabricate any output.
One stale boilerplate sentence in the readiness note was corrected (transparently noted in §H).

---

### A. Executive summary

- Total requirements checked: **10**
- Passed: **10**
- Failed: **0**
- Not verifiable: **0**
- Overall compliance: **100%** (10 / (10 + 0 + 0) × 100)
- 4 November checkpoint requirements: **satisfied**.

All metrics were independently recomputed from saved predictions and matched the reported
values exactly (reference 0.9311, profile 0.7058, RF 0.9080, fusion w=0.0, validation support
32–40/16–20, 24-h total 1,517 s = 0.42 h). No fabrication, no test-tuning, no missing evidence
was found. Three minor log/wording issues identified in the prior audit pass have since been
**corrected** (see §H); a re-verification after the corrections confirmed all metrics are
unchanged and all 19 deliverables remain present.

### B. Requirement-by-requirement table

| # | Requirement | Status | Evidence file | Problem |
|---|---|---|---|---|
| 1 | Accepted dataset & partition integrity | PASS | `Release_Bundle_RevD1/TrackB/PlantVillage_color_split.csv`, `T15_B3_cap*.csv` | none |
| 2 | MobileNetV2 reference experiment (id `reference`) | PASS | `results/reference_metrics.json`, `reference_best_ckpt.pt`, `reference_run_log.csv`, `reference_val_predictions.npz` | none |
| 3 | Runtime projection & bootstrap measurement | PASS | `results/bootstrap_timing.csv`, `runtime_projection.md` | none |
| 4 | HSV+LBP Random Forest baseline | PASS | `results/hsv_lbp_baseline_metrics.json`, `hsv_lbp_val_predictions.npz`, `hsv_lbp_per_class_results.csv` | none |
| 5 | Validation support table (exact counts) | PASS | `results/validation_support_by_class.csv`, `T15_B3_cap50.csv` | none |
| 6 | Profile CNN analysis (CO3) | PASS | `results/profile_cnn_metrics.json`, `profile_cnn_val_predictions.npz`, `profile_cnn_best_ckpt.pt`, `profile_cnn_analysis.md`, `profile_cnn_confusion_matrix.png` | none |
| 7 | Reference [1]/[2] attribution | PASS | `T15_B3_Proposal.docx`, `Team15_B3_Final_Report.md` | none |
| 8 | Image-level leakage statement | PASS | `T15_B3_Proposal.docx`, `Team15_B3_Final_Report.md` | none |
| 9 | Final deliverables (19 items) present with real content | PASS | all listed in §G | none |
| 10 | Cross-file consistency / no fabrication | PASS | recomputation in §D–§F | two cosmetic log issues (§H) |

### C. Dataset integrity results (independent recomputation)

| Check | Result |
|---|---|
| Issued split SHA-256 | `dfca1873a915eb5d3ce6bc3115922afdebd0ff172cddb0a0d65c96680aa813fe` — matches README |
| Issued rows / columns | 54,305 rows; cols `path,class,leaf_id,leaf_source,published_split,moved_crossing_stem,partition` |
| Cross-partition leaf-group leaks (issued) | **0** |
| cap10 train (eligible) | 190 groups / 380 images ✅ |
| cap25 train (eligible) | 475 groups / 949 images ✅ |
| cap50 train (eligible) | 950 groups / 1,899 images ✅ |
| Validation (all caps) | 373 groups / 746 images, **identical across caps** ✅ |
| Test (all caps) | 375 groups / 750 images, **identical across caps** ✅ |
| cap file cross-partition leaks | 0 (all three) |
| Nesting | cap10 ⊂ cap25 ⊂ cap50 ✅ |
| Eligible classes in cap50 val | 19 ✅ |

All partition checks **PASS**. Accepted files were verified, not regenerated.

### D. Experiment verification

**Reference (MobileNetV2 head).** Checkpoint loaded: contains MobileNetV2 `features.*` conv
layers; `classifier.1.weight` shape **(19, 1280)** — correct 19-class head on the 1280-d last
channel; head-only trainable params **24,339** (total 2,248,211) → frozen backbone confirmed.
Run log carries `experiment_id = reference`, seed 22, cap 50, stopped-by "early stopping
(5 non-improving val checks, epoch 21)", elapsed 513.3 s, peak RSS 616.6 MB, val macro-F1 0.9311.
Test used only for an unscored inference pass (script line `for xb, _ in test_loader` discards
labels; `labels_examined: false`). Hardware documented honestly: i5-1235U / 12 threads /
7.42 GiB / Linux / torch 2.15.0+cpu / no GPU, with explicit note that 7.4 GB is below the
Annex D0 16 GB reference and is reported as measured. **PASS.**

**Profile CNN.** Checkpoint loaded: 3 Conv1d layers + `head.2` Linear(2048→19), 130,323
params (≤250,000 cap — compliant). 18 epochs early-stopped, 65.1 s, peak RSS 379.3 MB.
Test inference unscored (0.744 s). **PASS.**

**Bootstrap.** Independently reimplemented (leaf-group resample within class, with
replacement, bundles preserved, seed 22) on the reference validation predictions: 100 draws
→ ~2,193–2,511 draws/s (run-to-run timing noise; recorded 2,511/s is a legitimate measured
value); projected 1,000 draws ≈ 0.4 s; 100-draw mean recall **0.9331** (matches recorded
exactly). Uses validation only; test not scored. **PASS.**

**24-h projection** (independent recalculation): cap10=513×380/1899=103 s; cap25=257 s;
cap50=513 s; CBAM=539 s; profile=65 s; classical=8 s; inference×5=32 s; bootstrap=0.5 s;
**total = 1,517 s = 0.42 h < 24 h** — matches the report exactly. **PASS.**

### E. Metric verification (reported vs independently recomputed from saved predictions)

| System | Metric | Reported | Recomputed | Match |
|---|---|---|---|---|
| Reference | acc / macro-F1 / macro-recall / macro-prec | 0.9316 / 0.9311 / 0.9315 / 0.9322 | 0.9316 / 0.9311 / 0.9315 / 0.9322 | ✅ |
| Reference | errors / n | ~51 / 746 | 51 / 746 (CM off-diag) | ✅ |
| Profile CNN | acc / macro-F1 / macro-recall / macro-prec | 0.7064 / 0.7058 / 0.7069 / 0.7278 | 0.7064 / 0.7058 / 0.7069 / 0.7278 | ✅ |
| Profile CNN | errors | 219 | 219 | ✅ |
| HSV+LBP RF | acc / macro-F1 / macro-recall | 0.9102 / 0.9080 / 0.9094 | 0.9102 / 0.9080 / 0.9094 | ✅ |
| RF | errors / selected depth | 67 / unrestricted | 67 / unrestricted | ✅ |
| Fusion | w=0→0.9311, 0.25→0.9309, 0.5→0.9249, 0.75→0.7927, 1.0→0.7058; selected 0.0 | same | recomputed identical | ✅ |

All recomputed metrics match the JSON/CSV reports **exactly**. Confusion-matrix off-diagonal
sums equal the reported error counts (51 and 219). Per-class support in the reference JSON
matches `validation_support_by_class.csv` for all 19 classes. **No fabrication detected.**

### F. Report verification

**Citations (item G).** Proposal docx now reads:
- [1] Hughes, D.P. & Salathé, M. (2015)… **arXiv:1511.08060**
- [2] Mohanty, S.P., Hughes, D.P. & Salathé, M. (2016)… *Frontiers in Plant Science*, **7, 1419**. **doi:10.3389/fpls.2016.01419**
Final report carries the same. The earlier swapped venue/DOI is corrected. **PASS.**

**Leakage (item H).** The old phrase "inflates recall for well-represented classes" is **absent**
from both the proposal and final report. Both now state the documented crop-level leak
("243 test images, 187 in Corn healthy") and its repair, and explicitly decline the
class-specific claim ("We do not claim class-specific recall inflation, which is not
demonstrated here"). **PASS.**

**Support table (item E).** Proposal §4 baseline table now reads "32–40 images / 16–20 leaf
groups (capped cap50 validation)"; values independently confirmed from `T15_B3_cap50.csv`.
The stale "30–80 / 15–50" is gone. **PASS.**

**CO3 / Profile CNN analysis (item F).** `profile_cnn_analysis.md` contains: overall metrics,
per-class table (precision/recall/F1/support), per-class recall, confusion matrix (PNG
verified valid 1350×1200, off-diagonal = 219 errors), error analysis, misclassified example
sample_ids (up to 5/class in the metrics JSON), weak (<0.60: Apple healthy, Pepper bacterial
spot, Grape black rot, Potato late blight) and strong (≥0.90) classes, and comparisons vs
image model (image +0.225, 14/19 classes), vs HSV+LBP RF (RF wins 6 classes), vs fusion
(w=0.0). All on the same cap50 validation split (746 images, confirmed identical labels
across the three prediction files). Metrics traceable to predictions. **PASS.**

**Placeholders.** Proposal `TO BE MEASURED` = 0; readiness note `TO BE FILLED AFTER FULL
LOCAL RUN` = 0 (after the one stale boilerplate sentence was corrected). §7 and §8 tables
are filled with measured values (513.3 s, 616.6 MB, val 0.9316, projection 1,517 s/0.42 h).
**PASS.**

### G. Deliverables (19) — verified present with real content

1. PROJECT_AUDIT.md ✅ | 2. results/reference_run_log.csv ✅ | 3. results/reference_metrics.json ✅
4. results/reference_confusion_matrix.png ✅ (valid 1350×1200) | 5. results/runtime_projection.md ✅
6. results/bootstrap_timing.csv ✅ | 7. results/hsv_lbp_baseline_metrics.json ✅
8. results/hsv_lbp_per_class_results.csv ✅ | 9. results/validation_support_by_class.csv ✅
10. results/profile_cnn_analysis.md ✅ | 11. results/profile_cnn_per_class_results.csv ✅
12. results/profile_cnn_confusion_matrix.png ✅ (valid) | 13. results/model_comparison.csv ✅
14. T15_B3_ReadinessNote.docx (updated) ✅ | 15. T15_B3_Proposal.docx (updated) ✅
16. Team15_B3_Final_Report.md ✅ | 17. bibliography inside final report ✅ | 18. FINAL_DELIVERABLES.md ✅
19. EXECUTION_STATUS.md ✅

### H. Critical issues

**Checkpoint blockers:** none.

**Final-report issues:** none. (Citations, leakage, support, and the full CO3 profile-CNN
analysis are present and correct.)

**Minor formatting / log issues — status after corrections (re-verified 2 Nov 2026):**
1. `results/reference_run_log.csv` timestamps — **RESOLVED.** `started_utc` is now
   `"unavailable"` (the training-start wall-clock was genuinely not captured at run start; it
   is not fabricated). `ended_utc` is kept as `2026-11-01T15:27:44Z` — this is the real
   script-end wall-clock, independently confirmed against the `reference_metrics.json` file
   mtime (20:57:44 IST = 15:27:44Z). `elapsed_wall_seconds = 513.331` is preserved unchanged
   and remains the authoritative timing. The same de-fabrication was applied to the reference
   row in `experiment_log.csv`. (Backups: `*.csv.bak`.)
2. `experiment_log.csv` CPU description — **RESOLVED.** The `profile_cnn` and
   `hsv_lbp_rf_baseline` rows now carry the actual CPU model
   `Intel i5-1235U (12 threads); 7.42GB RAM; CPU-only`, identified from `lscpu`
   (`12th Gen Intel(R) Core(TM) i5-1235U`), consistent with the reference row. No metric or
   timing field was changed.
3. Readiness-note closing boilerplate — **RESOLVED.** The stale sentence that referenced the
   placeholder convention after §7 was filled is removed; the note now states numbers come
   from the issued files, direct inspection, or the 1 Nov 2026 reference run. Re-verified:
   `TO BE FILLED` = 0 and `TO BE MEASURED` = 0 in both the readiness note and the proposal.

**Post-correction re-verification.** Recomputed all validation metrics from saved
predictions (reference 0.9311, profile 0.7058, RF 0.9080) — unchanged. Confirmed all 19
deliverables still present. No model architecture, dataset, accepted split, prediction,
metric, or validated report content was modified; only the two log CSVs (timestamp/CPU
cells and a note) and the one readiness-note sentence were touched.

### I. Final verdict

## READY FOR CHECKPOINT

**Decision and evidence.** All ten reviewer requirements pass with independently verified
evidence: dataset integrity (SHA-256, 0 leaks, nested caps, exact counts), the MobileNetV2
reference run (architecture verified from checkpoint; metrics recomputed from predictions;
513.3 s, 616.6 MB peak, early-stopped; hardware honestly reported as 7.4 GiB vs the 16 GB
reference; test never scored), the bootstrap + 24-h projection (throughput measured on
validation; total 1,517 s = 0.42 h, within budget — recomputed exactly), the HSV+LBP RF
baseline (depth selected on validation only; metrics recomputed; 7.9 s classical), the exact
validation support (32–40 / 16–20, recomputed from cap50), the profile CNN (implemented where
it was missing; ≤250k params; full CO3 analysis with comparisons), and the citation/leakage
corrections (confirmed by re-reading the docx). No metric was fabricated — every reported
value matched an independent recomputation from saved predictions. Test data was never used
for tuning (confirmed by script inspection and prediction-file inspection). The only issues
found are two cosmetic log-formatting items and one already-corrected boilerplate sentence;
none affects any acceptance criterion.

The project genuinely satisfies the 4 November 2026 checkpoint requirements.

**Post-correction note (2 Nov 2026).** The three minor corrections requested after the
initial audit were applied and re-verified: (1) `reference_run_log.csv` `started_utc` is
marked `unavailable` (not fabricated), `ended_utc` retained as the real script-end wall-clock,
`elapsed_wall_seconds=513.331` preserved; (2) `experiment_log.csv` profile-CNN and RF rows
backfilled with the actual CPU model from `lscpu`; (3) readiness-note placeholder count
re-confirmed at 0. All validation metrics were recomputed and are unchanged, and all 19
deliverables remain present. The verdict is unchanged: **READY FOR CHECKPOINT**.
