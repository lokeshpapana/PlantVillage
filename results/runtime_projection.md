# 24-Hour Runtime Projection — Team 15, Card B3 (Annex D0)

## 1. Bootstrap procedure (Annex D2)
Bootstrap = 1,000 draws of **leaf groups within each class**, resampled *with replacement*, **preserving image bundles** (all images of a resampled leaf group move together), seed 22. This produces percentile intervals for per-class recall and paired differences. It uses **predictions already in hand — no retraining** (Annex D0: 'bootstrapping over leaf groups using predictions you already have').

## 2. Throughput measurement (item C)
- **Partition used:** validation (the test partition is NOT scored before the results freeze on 13 Nov 2026).
- **Predictions used:** the reference MobileNetV2 head's real validation softmax predictions (`reference_val_predictions.npz`). Throughput does not depend on prediction quality, so validation is a valid throughput proxy.
- **Measured:** 100 draws in 0.0398 s = **2511.4 draws/s**.
- **Projected 1,000 draws:** 0.398 s (x10 scaling from the 100-draw subset).
- **Peak RSS during bootstrap:** 41.9 MB.
- Descriptive 100-draw validation macro-recall: mean 0.9331, 95% interval [0.9096, 0.9518] (illustrative; the scored test bootstrap with 1,000 draws is run post-freeze).

## 3. Measured components

- Measured reference fit (cap50, no-attention MobileNetV2 head): 513.3 s
- Measured profile CNN fit: 65.1 s
- Measured classical RF total: 7.9 s
- Measured bootstrap 1000-draw throughput: 0.398 s
- Measured test-inference pass (one model, 750 imgs): 6.384 s

## 4. Projection of the full required programme
Annex D0 B3 required neural fits = 5 (three image caps + profile + CBAM); fusion adds no fit; classical RF shares a 60-min allowance; bootstrap adds no fit.

| Stage | Projected time | Basis (MEASURED vs ESTIMATE) |
|---|---|---|
| Neural fit: cap10 (image, projected) | 103 s | ESTIMATE: T_ref x 380/1899 (image-count scaling) |
| Neural fit: cap25 (image, projected) | 257 s | ESTIMATE: T_ref x 949/1899 |
| Neural fit: cap50 reference (image, MEASURED) | 513 s | MEASURED |
| Neural fit: cap50+CBAM (image, projected) | 539 s | ESTIMATE: T_ref x 1.05 (small attention overhead) |
| Neural fit: profile CNN (MEASURED) | 65 s | MEASURED |
| Classical RF baseline (MEASURED) | 8 s | MEASURED; <=60 min allowance |
| Post-freeze test inference x5 (projected) | 32 s | ESTIMATE: T_inf x 5 scored passes |
| Bootstrap 1000 draws (MEASURED throughput) | 0.398 s | MEASURED; negligible |
| PROJECTED TOTAL | 1517 s (0.42 h) | sum of all stages above (incl. repeated inference + bootstrap) |

**Projected total (neural + classical + bootstrap): 1517 s = 0.42 h**, against the 24 h budget.

## 5. Verdict
Based on **measured** reference fit, profile fit, classical fit and bootstrap throughput, the required programme is projected to be **WITHIN** the 24 h budget on this 7.4 GiB / 12-thread CPU-only host (team machine 7.68 GB; reference machine 16 GB).

## 6. Assumptions, overheads and uncertainty
- **Measured vs estimate clearly separated** (column above). cap10/cap25 image fits are ESTIMATES from image-count scaling of the measured cap50 reference fit; the dominant cost is the frozen MobileNetV2 forward pass, which is ~linear in the number of images, so this scaling is a reasonable first-order estimate.
- **CBAM** cost estimated as +5% (small attention module over the last block); exact cost measured when that fit runs.
- **Post-freeze test inference** (5 scored passes) is outside the per-fit clock and counted separately; estimated as the measured single-pass time x 5.
- **Preprocessing/acquisition** (one-time, already done) is not counted in the per-fit budget; clone + integrity check completed (~1 h) and is a sunk cost.
- **Memory** is the binding constraint here, not time: the host has 7.4 GiB RAM (~2.9 GiB free at audit). The frozen-backbone fits fit comfortably (~0.8-1.5 GB peak RSS measured); the projection assumes no OOM-driven restarts. With 16 GB the same fits would run with more headroom but not materially faster (CPU-bound).
- **Uncertainty:** per-epoch wall time varies with background load; the 30-min per-fit D0 cap bounds any single fit regardless. The projection is therefore an upper-bound-style estimate, not a guarantee.
- **Test is NOT scored** in any of these measurements; the bootstrap throughput uses validation only, per item C.