"""
Team 15 · Card B3 · 22AIE304
Generate b3_split_ids.csv and b3_split_summary.csv from the issued
PlantVillage_color_split.csv.

Usage:
    python b3_generate_split.py

Inputs:
    Release_Bundle_RevD1/TrackB/PlantVillage_color_split.csv  (issued file)

Outputs:
    b3_split_ids.csv       -- all rows for the 19 B3-eligible classes
    b3_split_summary.csv   -- per-class × partition leaf-group and image counts
"""

import pandas as pd
from pathlib import Path

# ── 19 eligible classes (Annex D2, confirmed from PlantVillage_class_support.csv)
B3_ELIGIBLE = [
    "Apple___Apple_scab",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Soybean___healthy",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Spider_mites Two-spotted_spider_mite",
]

HERE = Path(__file__).parent
SPLIT_CSV = HERE / "Release_Bundle_RevD1" / "TrackB" / "PlantVillage_color_split.csv"
OUT_IDS = HERE / "b3_split_ids.csv"
OUT_SUMMARY = HERE / "b3_split_summary.csv"


def main():
    print(f"Reading {SPLIT_CSV} ...")
    df = pd.read_csv(SPLIT_CSV)
    print(f"  Total rows: {len(df)}")

    b3 = df[df["class"].isin(B3_ELIGIBLE)].copy()
    print(f"  B3-eligible rows: {len(b3)}")

    # --- Write full split-ID file
    b3.to_csv(OUT_IDS, index=False)
    print(f"  Written: {OUT_IDS}")

    # --- Per-class × partition summary: leaf groups and images
    summary_rows = []
    for cls in B3_ELIGIBLE:
        cls_df = b3[b3["class"] == cls]
        for part in ["train", "val", "test"]:
            part_df = cls_df[cls_df["partition"] == part]
            n_groups = part_df["leaf_id"].nunique()
            n_images = len(part_df)
            summary_rows.append({
                "class": cls,
                "partition": part,
                "leaf_groups": n_groups,
                "images": n_images,
            })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_SUMMARY, index=False)
    print(f"  Written: {OUT_SUMMARY}")

    # --- Print totals
    totals = summary.groupby("partition")[["leaf_groups", "images"]].sum()
    print("\nTotals across 19 classes:")
    print(totals.to_string())

    # --- Sanity: no leaf group appears in two partitions
    for cls in B3_ELIGIBLE:
        cls_df = b3[b3["class"] == cls]
        for lid in cls_df["leaf_id"].unique():
            parts = cls_df[cls_df["leaf_id"] == lid]["partition"].unique()
            assert len(parts) == 1, (
                f"LEAK: leaf_id '{lid}' in class '{cls}' appears in {parts}"
            )
    print("\nSanity check passed: no leaf group appears in two partitions.")


if __name__ == "__main__":
    main()
