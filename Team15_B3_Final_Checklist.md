# Final Checklist — What you must still run on your machine
**Team 15 · Card B3 · Before submission**

Everything in this checklist must be completed and the results inserted into the
indicated document before the deliverable is submitted. Nothing here involves
any new protocol decision — the split, the class universe and the feature
extraction are fully locked.

---

## A. Readiness Note §7 — the timed reference-configuration run (HIGHEST PRIORITY)

Run once, report, and **do not examine test metrics**:

```
python train_mobilenetv2.py \
    --split Release_Bundle_RevD1/TrackB/PlantVillage_color_split.csv \
    --cap 50 --seed 22 \
    --epochs 30 --time_limit_min 30 \
    --no_cbam \
    --output results/ref_run_cap50.json
```

Fill ALL of the following into **Readiness Note §7** (marked "TO BE FILLED AFTER LOCAL RUN"):

| Item | What to record | Where in §7 |
|---|---|---|
| Hardware | CPU core count, RAM (GB), OS | Hardware table |
| Thread settings | PyTorch num_workers, intra-op threads, inter-op threads | Thread table |
| Elapsed wall-clock time | From first training batch to end of last val pass + checkpoint save | Timing table |
| Aggregate CPU time | main-process `time.process_time()` + data-loader worker CPU time summed | Timing table |
| Epochs completed | Integer count | Timing table |
| Optimisation updates completed | Total gradient steps | Timing table |
| Which limit stopped the run | 30 epochs / 30 min elapsed / early stopping (5 non-improving val checks) | Timing table |
| Peak RAM | Peak memory during training (e.g. `tracemalloc` or OS task manager) | Timing table |
| Train + val loss per epoch | One row per completed epoch | Evidence of optimisation table |
| Validation pass completed | Yes/No, elapsed time | Inference table |
| Timed unscored inference pass | Run inference over the 375 test groups / 750 test images; record elapsed time; **do NOT look at predictions or labels** | Inference table |
| Projected total programme | Fill all rows in the projection table by scaling from the measured run | Projection table |

**Note:** If the 30-minute cap stops the run before the model has learned anything, that IS the finding. Report it, and the instructor will issue a corrected configuration by Tuesday 6 October 2026.

---

## B. Environment — pinned package versions (Readiness Note §4)

Run `pip freeze` in the Python 3.11.9 environment and fill in:

| Package | Version |
|---|---|
| Pillow | fill from `pip freeze` |
| NumPy | fill from `pip freeze` |
| scikit-learn | fill from `pip freeze` |
| pandas | fill from `pip freeze` |
| torchvision | fill from `pip freeze` |

Also commit `requirements.txt` (output of `pip freeze`) to the repository root.

---

## C. RF Baseline (Baseline Numbers section)

```
python baseline_rf.py \
    --split Release_Bundle_RevD1/TrackB/PlantVillage_color_split.csv \
    --cap 50 --seed 22 \
    --depth_choices 10 20 unrestricted \
    --output results/baseline_rf_cap50.json
```

Fill ALL of the following into **Team15_B3_Baseline_Numbers.md**:
- Overall validation and test macro-F1, macro-recall, accuracy
- Selected RF max depth
- Per-class precision, recall, F1 (19 rows) on the test set with exact support counts
- Elapsed time for each stage (feature extraction, depth selection, final fit, inference)

**Do not examine test metrics until after freezing every model choice.**

---

## D. Nothing else is missing before Week-2 submission

The following are complete and require no further action before submitting:

- ✅ `PlantVillage_color_split.csv` — issued file, used as-is
- ✅ `b3_split_ids.csv` — generated, sanity-checked (0 leaks), 31,850 rows
- ✅ `b3_split_summary.csv` — per-class × partition counts verified
- ✅ 19 eligible classes — confirmed against Annex D2 and `PlantVillage_class_support.csv`
- ✅ Capped counts — 190/380, 475/949, 950/1,899 (training); 373/746, 375/750 (val/test) — verified by script, match Annex D2 exactly
- ✅ Core experiments — match Card B3 word-for-word (no extra experiments, correct caps, usable recall ≥0.70, bootstrap over leaf groups only, 5 neural fits total)
- ✅ Split protocol locked — hash ordering deterministic, not redrawn

---

## E. Items due later (not for Week-2 submission)

| Item | Due |
|---|---|
| Reference list (≥10 references, ≥4 domain-specific) | Attach with Week-2 submission (does not count against 2-page limit) |
| All 5 neural fits | Week 5 demo (30 Oct 2026) |
| Core Experiment 1 and 2 results with bootstrap intervals | Results freeze (13 Nov 2026) |
| 4–6 page report, repository, defence | Week 8 (dates TBA) |
