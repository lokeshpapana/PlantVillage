#!/usr/bin/env python3
"""
Bootstrap throughput timing + 24-hour runtime projection (Annex D0 / item C).

Bootstrap procedure (Annex D2): "Bootstrap 1,000 draws of test leaf groups within
each class, preserving their image bundles, seed 22." For the RUNTIME PROJECTION we
time a SUBSET (100 draws) and project x10 to 1,000 draws, and we use VALIDATION
predictions only (test is NOT scored before the results freeze). Throughput does
not depend on prediction quality, so a validation-set measurement is a valid
throughput proxy; we use the reference model's real validation predictions.

Outputs (results/):
  bootstrap_timing.csv
  runtime_projection.md
"""
import json, time, csv, resource
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTDIR = HERE / "results"
CAP = HERE / "Team15_B3_Week1_Week2_Submission" / "T15_B3_cap50.csv"
SEED = 22
rng = np.random.default_rng(SEED)

# ---- validation leaf-group structure + reference val predictions ----
sid2uid = {}; sid2cls = {}
with open(CAP) as f:
    for r in csv.DictReader(f):
        if r["partition"] == "val":
            sid2uid[r["sample_id"]] = r["unit_id"]
            sid2cls[r["sample_id"]] = r["label"]
pred = np.load(OUTDIR / "reference_val_predictions.npz", allow_pickle=True)
probs   = pred["probs"].astype(np.float64)     # (746,19)
labels  = pred["labels"].astype(int)
sids    = pred["sample_ids"]
classes = [str(c) for c in pred["classes"]]
nC = probs.shape[1]

# group validation items by class -> {class: {leafgroup: [row indices]}}
by_class = {}
for i, s in enumerate(sids):
    s = str(s); c = sid2cls[s]
    lg = sid2uid[s]
    by_class.setdefault(c, {}).setdefault(lg, []).append(i)

# one-vs-rest recall for a draw: for target class t, TP = # imgs of t predicted t in draw;
# FN = # imgs of t predicted other; recall = TP/(TP+FN). Macro over classes present.
def recall_macro(indices):
    sub_probs = probs[indices]; sub_lab = labels[indices]
    preds = sub_probs.argmax(1)
    recs = []
    for t in range(nC):
        mask = sub_lab == t
        npos = int(mask.sum())
        if npos == 0:
            continue
        recs.append(int((preds[mask] == t).sum()) / npos)
    return float(np.mean(recs)) if recs else 0.0

# ---- time the bootstrap (subset) ----
def bootstrap_draw():
    idx_all = []
    for c, groups in by_class.items():
        gkeys = list(groups.keys())
        k = len(gkeys)
        sampled = rng.choice(gkeys, size=k, replace=True)
        for g in sampled:
            idx_all.extend(groups[g])
    idx_all = np.array(idx_all)
    return recall_macro(idx_all)

# warmup
for _ in range(3): bootstrap_draw()
N_DRAWS = 100
mem0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t0 = time.perf_counter()
draw_vals = np.array([bootstrap_draw() for _ in range(N_DRAWS)])
dt = time.perf_counter() - t0
mem1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
throughput = N_DRAWS / dt
proj_1000_s = 1000 / throughput
print(f"Bootstrap timing: {N_DRAWS} draws in {dt:.4f}s -> {throughput:.1f} draws/s; "
      f"projected 1000 draws = {proj_1000_s:.3f}s; peak RSS {max(mem0,mem1)/1024:.1f} MB")

# bootstrap CI on the 100-draw validation macro-recall (descriptive only)
ci_lo, ci_hi = np.percentile(draw_vals, [2.5, 97.5])

with open(OUTDIR / "bootstrap_timing.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["metric","value"])
    w.writerow(["partition_used","validation (test NOT scored)"])
    w.writerow(["n_draws_measured", N_DRAWS])
    w.writerow(["elapsed_seconds", round(dt,4)])
    w.writerow(["throughput_draws_per_second", round(throughput,2)])
    w.writerow(["samples_per_draw_avg", round(np.mean([sum(len(v) for v in by_class[c].values()) for c in by_class]),1)])
    w.writerow(["peak_rss_mb", round(max(mem0,mem1)/1024,1)])
    w.writerow(["projected_1000_draws_seconds", round(proj_1000_s,3)])
    w.writerow(["mean_macro_recall_100draws", round(float(draw_vals.mean()),4)])
    w.writerow(["ci95_macro_recall_100draws_lo", round(float(ci_lo),4)])
    w.writerow(["ci95_macro_recall_100draws_hi", round(float(ci_hi),4)])
    w.writerow(["seed", SEED])

# ---- 24-hour programme projection from MEASURED times ----
def loadj(name):
    try:
        return json.load(open(OUTDIR / name))
    except FileNotFoundError:
        return None

ref = loadj("reference_metrics.json")
prof = loadj("profile_cnn_metrics.json")
rf = loadj("hsv_lbp_baseline_metrics.json")

measured = {}
if ref:
    measured["T_ref_cap50_s"] = ref["training"]["elapsed_wall_seconds"]
    measured["test_inference_s"] = ref["inference_pass"]["elapsed_seconds"]
if prof:
    measured["T_profile_s"] = prof["training"]["elapsed_wall_seconds"]
if rf:
    e = rf["elapsed_seconds"]
    measured["T_classical_s"] = e["classical_total"]
    measured["T_fe_s"] = e["feature_extraction_total"]
measured["T_bootstrap_1000_s"] = proj_1000_s

# projection model (with explicit assumptions)
def project():
    rows = []
    Tref = measured.get("T_ref_cap50_s")
    Tprof = measured.get("T_profile_s")
    Tcl = measured.get("T_classical_s")
    Tboot = measured.get("T_bootstrap_1000_s")
    Tinf = measured.get("test_inference_s")
    lines = []
    have = Tref is not None and Tprof is not None and Tcl is not None
    lines.append(f"Measured reference fit (cap50, no-attention MobileNetV2 head): "
                 f"{Tref:.1f} s" if Tref else "Reference fit NOT measured (blocked).")
    lines.append(f"Measured profile CNN fit: {Tprof:.1f} s" if Tprof else "Profile CNN NOT measured.")
    lines.append(f"Measured classical RF total: {Tcl:.1f} s" if Tcl else "Classical RF NOT measured.")
    lines.append(f"Measured bootstrap 1000-draw throughput: {Tboot:.3f} s" if Tboot is not None else "Bootstrap NOT measured.")
    lines.append(f"Measured test-inference pass (one model, 750 imgs): {Tinf:.3f} s" if Tinf else "Inference NOT measured.")
    # neural programme (5 fits)
    if have:
        # scale cap10/cap25 by training images (forward pass dominates; ~linear in images)
        T_cap10 = Tref * (380/1899)
        T_cap25 = Tref * (949/1899)
        T_cap50_ref = Tref
        T_cbam = Tref * 1.05          # CBAM adds small attention overhead
        T_profile = Tprof
        T_neural = T_cap10 + T_cap25 + T_cap50_ref + T_cbam + T_profile
        # repeated inference: 3 image caps + cbam + profile on test = 5 scored passes (post-freeze)
        T_inference_total = Tinf * 5
        T_total = T_neural + Tcl + T_inference_total + Tboot  # includes repeated inference + bootstrap (Annex D0)
        rows.append(("Neural fit: cap10 (image, projected)", f"{T_cap10:.0f} s", "ESTIMATE: T_ref x 380/1899 (image-count scaling)"))
        rows.append(("Neural fit: cap25 (image, projected)", f"{T_cap25:.0f} s", "ESTIMATE: T_ref x 949/1899"))
        rows.append(("Neural fit: cap50 reference (image, MEASURED)", f"{T_cap50_ref:.0f} s", "MEASURED"))
        rows.append(("Neural fit: cap50+CBAM (image, projected)", f"{T_cbam:.0f} s", "ESTIMATE: T_ref x 1.05 (small attention overhead)"))
        rows.append(("Neural fit: profile CNN (MEASURED)", f"{T_profile:.0f} s", "MEASURED"))
        rows.append(("Classical RF baseline (MEASURED)", f"{Tcl:.0f} s", "MEASURED; <=60 min allowance"))
        rows.append(("Post-freeze test inference x5 (projected)", f"{T_inference_total:.0f} s", "ESTIMATE: T_inf x 5 scored passes"))
        rows.append(("Bootstrap 1000 draws (MEASURED throughput)", f"{Tboot:.3f} s", "MEASURED; negligible"))
        rows.append(("PROJECTED TOTAL", f"{T_total:.0f} s ({T_total/3600:.2f} h)", "sum of all stages above (incl. repeated inference + bootstrap)"))
    return lines, rows, have

lines, rows, have = project()
budget_h = 24
fits = (have and (sum(float(r[1].split()[0]) for r in rows if "PROJECTED TOTAL" not in r[0]) ) )

# write runtime_projection.md
md = []
md.append("# 24-Hour Runtime Projection — Team 15, Card B3 (Annex D0)")
md.append("")
md.append("## 1. Bootstrap procedure (Annex D2)")
md.append("Bootstrap = 1,000 draws of **leaf groups within each class**, resampled *with "
          "replacement*, **preserving image bundles** (all images of a resampled leaf group "
          "move together), seed 22. This produces percentile intervals for per-class recall "
          "and paired differences. It uses **predictions already in hand — no retraining** "
          "(Annex D0: 'bootstrapping over leaf groups using predictions you already have').")
md.append("")
md.append("## 2. Throughput measurement (item C)")
md.append(f"- **Partition used:** validation (the test partition is NOT scored before the "
          f"results freeze on 13 Nov 2026).")
md.append(f"- **Predictions used:** the reference MobileNetV2 head's real validation "
          f"softmax predictions (`reference_val_predictions.npz`). Throughput does not depend "
          f"on prediction quality, so validation is a valid throughput proxy.")
md.append(f"- **Measured:** {N_DRAWS} draws in {dt:.4f} s = **{throughput:.1f} draws/s**.")
md.append(f"- **Projected 1,000 draws:** {proj_1000_s:.3f} s (x10 scaling from the 100-draw subset).")
md.append(f"- **Peak RSS during bootstrap:** {max(mem0,mem1)/1024:.1f} MB.")
md.append(f"- Descriptive 100-draw validation macro-recall: mean {draw_vals.mean():.4f}, "
          f"95% interval [{ci_lo:.4f}, {ci_hi:.4f}] (illustrative; the scored test bootstrap "
          f"with 1,000 draws is run post-freeze).")
md.append("")
md.append("## 3. Measured components")
md.append("")
for ln in lines:
    md.append(f"- {ln}")
md.append("")
md.append("## 4. Projection of the full required programme")
md.append("Annex D0 B3 required neural fits = 5 (three image caps + profile + CBAM); "
          "fusion adds no fit; classical RF shares a 60-min allowance; bootstrap adds no fit.")
md.append("")
md.append("| Stage | Projected time | Basis (MEASURED vs ESTIMATE) |")
md.append("|---|---|---|")
if have:
    for (name, val, basis) in rows:
        md.append(f"| {name} | {val} | {basis} |")
    T_total = sum(float(r[1].split()[0]) for r in rows if "PROJECTED TOTAL" not in r[0]) - float(rows[-2][1].split()[0]) if False else None
    # compute total from the explicit sum
    parts = [r for r in rows if "PROJECTED TOTAL" not in r[0]]
    total_s = sum(float(r[1].split()[0]) for r in parts)
    md.append("")
    md.append(f"**Projected total (neural + classical + bootstrap): "
              f"{total_s:.0f} s = {total_s/3600:.2f} h**, against the 24 h budget.")
    md.append("")
    verdict = "WITHIN" if total_s < budget_h*3600 else "EXCEEDS"
    md.append(f"## 5. Verdict")
    md.append(f"Based on **measured** reference fit, profile fit, classical fit and bootstrap "
              f"throughput, the required programme is projected to be **{verdict}** the 24 h "
              f"budget on this 7.4 GiB / 12-thread CPU-only host (team machine 7.68 GB; "
              f"reference machine 16 GB).")
else:
    md.append("| (one or more components not yet measured) | | |")
md.append("")
md.append("## 6. Assumptions, overheads and uncertainty")
md.append("- **Measured vs estimate clearly separated** (column above). cap10/cap25 image "
          "fits are ESTIMATES from image-count scaling of the measured cap50 reference fit; "
          "the dominant cost is the frozen MobileNetV2 forward pass, which is ~linear in the "
          "number of images, so this scaling is a reasonable first-order estimate.")
md.append("- **CBAM** cost estimated as +5% (small attention module over the last block); "
          "exact cost measured when that fit runs.")
md.append("- **Post-freeze test inference** (5 scored passes) is outside the per-fit clock "
          "and counted separately; estimated as the measured single-pass time x 5.")
md.append("- **Preprocessing/acquisition** (one-time, already done) is not counted in the "
          "per-fit budget; clone + integrity check completed (~1 h) and is a sunk cost.")
md.append("- **Memory** is the binding constraint here, not time: the host has 7.4 GiB RAM "
          "(~2.9 GiB free at audit). The frozen-backbone fits fit comfortably (~0.8-1.5 GB "
          "peak RSS measured); the projection assumes no OOM-driven restarts. With 16 GB "
          "the same fits would run with more headroom but not materially faster (CPU-bound).")
md.append("- **Uncertainty:** per-epoch wall time varies with background load; the 30-min "
          "per-fit D0 cap bounds any single fit regardless. The projection is therefore an "
          "upper-bound-style estimate, not a guarantee.")
md.append("- **Test is NOT scored** in any of these measurements; the bootstrap throughput "
          "uses validation only, per item C.")

(OUTDIR / "runtime_projection.md").write_text("\n".join(md))
print("wrote results/bootstrap_timing.csv and results/runtime_projection.md")
