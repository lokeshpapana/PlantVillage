# PROJECT_AUDIT.md — Team 15, Card B3 (22AIE304 Deep Learning)

Audit performed 1–2 November 2026, ahead of the 4 November 2026 checkpoint.
All claims below are traceable to files on disk or to commands run during the audit.

---

## 1. Project identity

- **Card:** B3 — Team 15 — Strategy S1 — Catalogue P45
- **Track:** B — Crop disease (PlantVillage)
- **Question:** Which of the 19 eligible leaf-group classes reach usable recall (≥0.70) at the 50-group reference cap, and how does per-class recall change across nested caps of 10/25/50 leaf groups per class.
- **Members:** R.Deekith (u4aie24059), K.Ravi (u4aie24062), P.Lokesh (u4aie24034)

## 2. Directory structure (what exists)

| Path | Role | Status |
|---|---|---|
| `Release_Bundle_RevD1/docs/` | `Assignment_Cards_RevD1.md`, `Student_Handout_RevD1.md`, `Dataset_Manifests_RevD1.md` (source of truth: B3 card, Annex D0, Annex D2, Handout §4/§8/§9) | Present, read |
| `Release_Bundle_RevD1/TrackB/PlantVillage_color_split.csv` | Issued frozen split (54,305 rows) | SHA-256 `dfca1873…13fe` **verified** |
| `Release_Bundle_RevD1/TrackB/PlantVillage_class_support.csv` | Per-class group/image support | Present |
| `Release_Bundle_RevD1/TrackB/B1_common_label_map.csv` | Common label map | Present (B1; B3 uses 19-class subset) |
| `PlantVillage-Dataset/raw/color/` | Image set (54,305 JPEG/PNG, 256×256, 38 classes) | Present |
| `Team15_B3_Week1_Week2_Submission/T15_B3_cap10.csv`, `cap25.csv`, `cap50.csv`, `split_summary.csv` | Accepted cap split-ID files (54,305 rows each) | Present, integrity **verified** |
| `Team15_B3_Week1_Week2_Submission/T15_B3_ReadinessNote.docx`, `T15_B3_Proposal.docx` | Accepted Week-1/Week-2 reports | Present, extracted |
| `b3_split_ids.csv`, `b3_split_summary.csv`, `b3_generate_split.py` | Derived 19-class split IDs + generator | Present, regenerated identically |
| `run_b3_reference_fit.py`, `fill_section7.py` | MobileNetV2 reference-run + docx-fill scripts | Present but **Windows-pathed, not runnable on this Linux host as-is** |
| `b3_week1_reference_run.json` | Week-1 pipeline-start probe (0.301 s, 3 epochs) | Placeholder only — **not** the real reference run |
| `environment_info.json` | Reported dev environment (Win10, Py3.11.9, torch 2.14+cpu) | Differs from this audit host |

## 3. Data and split integrity (Phase 2) — VERIFIED, no discrepancy

Verified directly against the accepted files (no regeneration):

- Issued split SHA-256 = `dfca1873a915eb5d3ce6bc3115922afdebd0ff172cddb0a0d65c96680aa813fe` (matches README).
- 54,305 rows; columns `path,class,leaf_id,leaf_source,published_split,moved_crossing_stem,partition`.
- 0 leaf groups appear in two partitions (issued and all three cap files).
- Cap10: train 380 img/190 grp; Cap25: 949/475; Cap50: 1899/950 — eligible classes only.
- Val 746 img/373 grp and Test 750 img/375 grp — **identical across all three caps**.
- Nesting: cap-10 ⊂ cap-25 ⊂ cap-50 (training unit-IDs) — confirmed.
- 19 eligible classes confirmed against Annex D2.

These exactly match the reviewers' accepted description. **The accepted files correspond to the project files.**

## 4. Exact validation support (Phase 6) — DONE

Extracted directly from `T15_B3_cap50.csv` → `results/validation_support_by_class.csv`.

- Validation image range: **32–40** per class. Validation leaf-group range: **16–20** per class.
- Total val 746 images / 373 groups; test 750 images / 375 groups.

This **corrects** the proposal §4 baseline table, which stated "30–80 images / 15–50 leaf groups" (wrong). The expected ranges (32–40 images, 16–20 groups) are confirmed.

## 5. Hardware / environment

| | Original dev env (reported) | This audit host (where experiments now run) |
|---|---|---|
| OS | Windows 10 | Linux (x86_64) |
| Python | 3.11.9 | 3.14.3 |
| CPU | 12-core | 12th-gen Intel i5-1235U, 12 threads |
| RAM | 7.68 GB | **7.4 GiB total, ~2.9 GiB free at audit** |
| GPU | None | None |
| torch | 2.14.0+cpu | **2.15.0+cpu** (installed for this audit) |
| torchvision | 0.29.0 | **0.29.2+cpu** (installed) |

**Hardware difference to report (reviewer item B):** the reviewers' reference machine is 16 GB RAM / 6–10 cores (Annex D0). The team's reported machine is 7.68 GB / 12 cores. This audit host is 7.4 GiB / 12 cores — closest to the team machine, materially below the 16 GB reference. Memory measurements are reported as measured, not normalised to 16 GB.

## 6. Experiment status vs. reviewer requirements

| Req. | Item | Existing state | Action |
|---|---|---|---|
| B | MobileNetV2 reference run (cap50, frozen head, seed 22, `reference`) | Script exists but Windows-pathed; only a 0.3 s probe logged | Rewrite Linux paths, run real run, log `reference`, peak RAM, hardware |
| C | 24-h runtime projection + bootstrap timing | Projection table empty in readiness note | Time bootstrap on validation predictions; write `runtime_projection.md`, `bootstrap_timing.csv` |
| D | HSV+LBP RF baseline (val macro-F1, per-class recall+support) | Protocol locked in `Baseline_Numbers.md`; `baseline_rf.py` never committed; all metrics "TBM" | Implement + run `baseline_rf.py`; write metrics JSON + per-class CSV |
| E | Correct validation support | Proposal has wrong range (30–80 / 15–50) | DONE: `results/validation_support_by_class.csv` (32–40 / 16–20) |
| F | Profile CNN reference-run analysis | **Not implemented** — only planned in proposal §6 | Implement 1-D profile CNN (≤250k params), run, analyse vs image/baseline/fusion |
| G | Citation [1]/[2] | Swapped: Hughes&Salathé given Mohanty's Frontiers venue/DOI; Mohanty missing DOI | Fix: [1]=arXiv:1511.08060 (2015); [2]=Frontiers Plant Sci 7:1419 (2016), doi:10.3389/fpls.2016.01419 |
| H | Leakage statement | Claims unproven "inflates recall for well-represented classes" | Narrow to documented 243-image crop-leakage (Annex D2); drop class-specific claim |

## 7. Missing components (to be implemented)

1. `baseline_rf.py` (HSV 512-D + LBP 10-D + RF) — **does not exist**.
2. Profile CNN (1-D, ≤250k params) — **does not exist** (only described in proposal).
3. A real MobileNetV2 reference run — **not yet executed** (only 0.3 s probe).
4. Bootstrap timing / runtime projection artefacts — **not produced**.
5. Model-comparison artefacts (profile vs image vs RF vs fusion) — **not produced**.
6. Citation + leakage fixes in reports — **not applied**.
7. `requirements.txt` for this environment — not present.

## 8. Execution risks

- **Memory.** ~2.9 GiB free at audit time; MobileNetV2 frozen-head training at batch 32/128×128 is modest (~1–1.5 GB) but close to the free budget. Mitigation: `num_workers=0`, batch 32, fall back to batch 16 if OOM; swap (7.4 GiB) available.
- **CPU-only training time.** Annex D2's instructor figure (~122 s/epoch on 2 cores over 10,766 images) implies ~20–25 s/epoch over 1,899 images → ~30 epochs fits the 30-min D0 limit. Profile CNN is far smaller.
- **Pretrained-weights download** (MobileNetV2 IMAGENET1K_V1, ~14 MB) requires network; network is available (pip succeeded).
- **No GPU.** Acceptable per Annex D0 / Handout §1 ("No GPU is required or expected").
- **Test-set governance.** Test scored only at the results freeze (13 Nov); this checkpoint (4 Nov) uses **validation** metrics only. Bootstrap throughput measured on validation.

## 9. What was already correct (no change needed)

- The split protocol, capped counts, 19-class universe, and per-class uncapped support in the readiness note.
- The HSV+LBP feature definition (512-D HSV joint 8×8×8 + 10-D uniform LBP = 522-D) and RF settings (200 trees, seed 22, depth ∈ {10,20,unrestricted}).
- The accepted cap files and split summary.
- The data-acquisition route and integrity checks.


---

## 10. Post-execution status (updated 2 Nov 2026)

All reviewer requirements A–H are addressed with measured evidence. Summary:

| Req | Status | Headline result (validation, cap50) |
|---|---|---|
| B reference run | ✅ DONE | MobileNetV2 head, 21 ep early-stopped, 513.3 s, peak 616.6 MB; val macro-F1 0.9311; test not scored |
| C 24-h projection | ✅ DONE | bootstrap 2,511 draws/s; programme ≈ 0.42 h < 24 h (measured+estimates) |
| D HSV+LBP RF | ✅ DONE | depth=unrestricted; val macro-F1 0.9080; per-class CSV |
| E val support | ✅ DONE | 32–40 img / 16–20 groups per class (validation_support_by_class.csv) |
| F profile CNN | ✅ DONE (implemented+run) | 130k params; val macro-F1 0.7058; full analysis + comparisons |
| G citations | ✅ DONE | [1]=arXiv:1511.08060 (Hughes&Salathé 2015); [2]=Frontiers 7:1419 + DOI (Mohanty 2016) |
| H leakage | ✅ DONE | narrowed to documented 243-image crop leak; class-specific claim removed |

Pre-existing blocker (no torch on Linux/Py3.14) **resolved** (torch 2.15.0+cpu installed; reference script rewritten for Linux paths). No blockers remain for the 4 Nov checkpoint. Test scoring + cap10/cap25/CBAM fits + test bootstrap are deferred to post-freeze **by design** (not blockers).
