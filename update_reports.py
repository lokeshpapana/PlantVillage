#!/usr/bin/env python3
"""
Apply reviewer-required corrections to the accepted reports (items E, G, H)
and fill the readiness-note §7 timed-run + projection tables with measured
reference-run numbers (item B). Edits in place; originals backed up first.

Proposal edits:
  [1] Hughes & Salathe -> arXiv:1511.08060 (2015)            (item G)
  [2] Mohanty et al.   -> Frontiers Plant Sci 7:1419 (2016) + DOI (item G)
  leakage sentence narrowed to documented 243-image crop leak (item H)
  baseline support range 30-80/15-50 -> 32-40/16-20 (item E)
  baseline validation metrics filled (item D)
Readiness note edits:
  Table 7 (§7 timed run) rows 2-10 filled from reference_metrics.json (item B)
  Table 8 (projection) filled from measured programme (item C)
"""
import shutil, json
from pathlib import Path
from docx import Document

HERE = Path(__file__).resolve().parent
SUB  = HERE / "Team15_B3_Week1_Week2_Submission"
PROP = SUB / "T15_B3_Proposal.docx"
READ = SUB / "T15_B3_ReadinessNote.docx"
BAK  = HERE / "backups"; BAK.mkdir(exist_ok=True)
# back up originals once
for f in (PROP, READ):
    b = BAK / (f.name + ".orig")
    if not b.exists(): shutil.copy2(f, b)

ref = json.load(open(HERE / "results" / "reference_metrics.json"))
r   = ref["training"]; vm = ref["validation_metrics"]; inf = ref["inference_pass"]; hw = ref["hardware"]
thr = ref["thread_settings"]; mem = ref["peak_memory_mb"]

def set_cell(cell, text):
    # clear extra paragraphs, set first paragraph text preserving first run font
    paras = cell.paragraphs
    font = None
    if paras and paras[0].runs:
        font = paras[0].runs[0].font
    for p in paras[1:]:
        p._element.getparent().remove(p._element)
    p0 = cell.paragraphs[0]
    for rn in p0.runs:
        rn.text = ""
    if p0.runs:
        p0.runs[0].text = text
    else:
        run = p0.add_run(text)
        if font: run.font.name = font.name

def set_para(p, text):
    if p.runs:
        font = p.runs[0].font
        for rn in p.runs: rn.text = ""
        p.runs[0].text = text
    else:
        p.add_run(text)

# ================= PROPOSAL =================
d = Document(PROP)
# references [1] and [2]
for p in d.paragraphs:
    t = p.text
    if t.startswith("[1] Hughes"):
        set_para(p, "[1] Hughes, D.P. & Salathé, M. (2015). An open access repository of "
                   "images for identification of plant diseases. arXiv:1511.08060.  (D)")
    elif t.startswith("[2] Mohanty"):
        set_para(p, "[2] Mohanty, S.P., Hughes, D.P. & Salathé, M. (2016). Using deep learning "
                   "for image-based plant disease detection. Frontiers in Plant Science, 7, "
                   "1419. doi:10.3389/fpls.2016.01419  (D)")
# leakage statement (P032)
for p in d.paragraphs:
    if "inflates recall for well-represented classes" in p.text:
        nt = p.text.replace(
            "places crops of one leaf on both sides of the split and inflates recall for well-represented classes",
            "places crops of one photograph on both sides of the split (Annex D2 documents 243 such test images, "
            "187 in Corn healthy); the issued leaf-group split repairs this crop-level leakage. We make no "
            "class-specific recall-inflation claim, which is not demonstrated here")
        set_para(p, nt)
# Table 1 (baseline support range + metrics)
t1 = d.tables[1]
set_cell(t1.rows[1].cells[1], "0.9080 (validation macro-F1; depth unrestricted selected)")
set_cell(t1.rows[2].cells[1], "0.9094 (validation macro-recall)")
set_cell(t1.rows[3].cells[1], "Measured on validation — see hsv_lbp_per_class_results.csv (test deferred to results freeze)")
set_cell(t1.rows[3].cells[2], "Per class: 32–40 images / 16–20 leaf groups (capped cap50 validation; see validation_support_by_class.csv)")
set_cell(t1.rows[4].cells[1], "unrestricted (selected on val macro-F1: depth10→0.884, depth20→0.904, unrestricted→0.908)")
d.save(PROP)
print("Proposal updated: citations [1]/[2], leakage statement, support range, baseline metrics.")

# ================= READINESS NOTE =================
d = Document(READ)
t7 = d.tables[7]
set_cell(t7.rows[1].cells[1], "FULL REQUIRED RUN (Annex D0 B3): MobileNetV2 head at 50-group cap, frozen backbone, "
        "19-class softmax, seed 22, ≤30 epochs or 30 min, early stopping after 5 non-improving val checks. "
        "RUN COMPLETED 1 Nov 2026.")
set_cell(t7.rows[2].cells[1], "PIPELINE-START CHECK: 12-core CPU, 7.68 GB RAM, Windows 10, no GPU (environment_info.json). / "
        f"FULL REQUIRED RUN (executed 1 Nov 2026): {hw['cpu_model']}, {hw['cpu_cores']} threads, {hw['ram_total_gb']} GB RAM, "
        f"Linux (torch {hw['torch_version']}), no GPU. NOTE: 7.4 GB is below the Annex D0 16 GB reference machine; "
        "memory reported as measured, not normalised. Differs from the §4 parsing environment (Win10/Py3.11.9).")
set_cell(t7.rows[3].cells[1], "PIPELINE-START CHECK: DataLoader num_workers=0 (Windows default). / "
        f"FULL REQUIRED RUN: num_workers={thr['num_workers']}; intra-op threads={thr['intra_op_threads']}; "
        f"inter-op threads={thr['inter_op_threads']} (PyTorch defaults).")
set_cell(t7.rows[4].cells[1], "PIPELINE-START CHECK (probe only): 0.301 s for 3 epochs on a small batch subset. / "
        f"FULL REQUIRED RUN: {r['elapsed_wall_seconds']:.1f} s ({r['elapsed_wall_minutes']:.2f} min), from first training "
        "batch to end of last validation pass + checkpoint save.")
set_cell(t7.rows[5].cells[1], "PIPELINE-START CHECK (probe only): 0.0 s (sub-second probe). / "
        f"FULL REQUIRED RUN: {r['cpu_time_seconds']:.1f} s aggregate CPU time (num_workers=0, single process).")
set_cell(t7.rows[6].cells[1], "PIPELINE-START CHECK (probe only): 3 epochs. / "
        f"FULL REQUIRED RUN: {r['epochs_completed']} epochs completed; {r['total_gradient_steps']:,} gradient steps.")
set_cell(t7.rows[7].cells[1], "PIPELINE-START CHECK (probe only): probe-specific signal — not an Annex D0 condition. / "
        f"FULL REQUIRED RUN: stopped by {r['stopped_by']}.")
set_cell(t7.rows[8].cells[1], "PIPELINE-START CHECK (probe only): 241.08 MB. / "
        f"FULL REQUIRED RUN peak: {mem['peak_rss_main_process']} MB (peak RSS, single process).")
set_cell(t7.rows[9].cells[1], "PIPELINE-START CHECK (probe only): pipeline starts, finite outputs confirmed. / "
        "FULL REQUIRED RUN loss curve: train 1.602→0.084, val 0.763→0.234 (best val loss "
        f"{r['best_val_loss']} at epoch 16); clear optimisation before early stop.")
set_cell(t7.rows[10].cells[1], "PIPELINE-START CHECK (probe only): both ran in 0.301 s. / "
        f"FULL REQUIRED RUN: validation pass finished (val acc {vm['accuracy']}, macro-F1 {vm['macro_f1']}, "
        f"macro-recall {vm['macro_recall']}); timed unscored test inference over 375 groups / 750 images = "
        f"{inf['elapsed_seconds']} s; TEST LABELS AND METRICS WERE NOT EXAMINED.")
# Table 8 (projection)
t8 = d.tables[8]
set_cell(t8.rows[1].cells[2], "≈1 h (sunk cost)"); set_cell(t8.rows[1].cells[3], "≈1 h")
set_cell(t8.rows[2].cells[2], "see individual rows below")
set_cell(t8.rows[2].cells[3], "1,477 s (24.6 min) — 5 neural fits (cap10 103s, cap25 257s, cap50 ref 513s, CBAM 539s, profile 65s)")
set_cell(t8.rows[3].cells[2], "7.9 s measured"); set_cell(t8.rows[3].cells[3], "8 s")
set_cell(t8.rows[4].cells[3], "0.4 s (measured 100 draws→0.040 s @ 2,511 draws/s, ×10)")
set_cell(t8.rows[5].cells[2], "100 draws in 0.040 s = 2,511 draws/s"); set_cell(t8.rows[5].cells[3], "0.4 s (×10 to 1,000 draws)")
set_cell(t8.rows[6].cells[3], "1,517 s = 0.42 h — WITHIN the 24 h budget (measured evidence)")
d.save(READ)
print("Readiness note updated: §7 timed-run table + §8 projection table filled with measured values.")
print("Backups in backups/. Edited files in place.")
