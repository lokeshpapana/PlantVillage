#!/usr/bin/env python3
"""
Generate professional IEEE/Course compliant DOCX and PDF for Team 15 Card B3 Final Report.
Uses python-docx to generate Team15_B3_Final_Report.docx and converts to Team15_B3_Final_Report.pdf via LibreOffice.
"""

import os, subprocess
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

doc = docx.Document()

# Page Setup: Letter / standard A4 with 0.75 in margins for concise 4-6 page layout
for section in doc.sections:
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

# Styling helper functions
def set_cell_background(cell, color_hex):
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)

def set_cell_margins(cell, top=80, bottom=80, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('w:top', top), ('w:bottom', bottom), ('w:left', left), ('w:right', right)]:
        node = OxmlElement(m)
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def add_header(text, level=1):
    h = doc.add_heading(text, level=level)
    h.paragraph_format.space_before = Pt(8)
    h.paragraph_format.space_after = Pt(3)
    h.paragraph_format.keep_with_next = True
    for r in h.runs:
        r.font.name = "Calibri"
        if level == 1:
            r.font.size = Pt(13)
            r.font.bold = True
            r.font.color.rgb = RGBColor(16, 44, 87)
        elif level == 2:
            r.font.size = Pt(11)
            r.font.bold = True
            r.font.color.rgb = RGBColor(40, 70, 110)
    return h

def add_p(text, bold_prefix=None, space_after=4):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.08
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.bold = True
        r_pre.font.name = "Calibri"
        r_pre.font.size = Pt(9.5)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(9.5)
    return p

# 1. Title and Metadata
title = doc.add_paragraph()
title.paragraph_format.space_before = Pt(0)
title.paragraph_format.space_after = Pt(2)
title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
r_title = title.add_run("Which Leaf Diseases Are Hard, and How Many Training Images Do You Need?")
r_title.font.name = "Calibri"
r_title.font.size = Pt(16)
r_title.font.bold = True
r_title.font.color.rgb = RGBColor(16, 44, 87)

sub = doc.add_paragraph()
sub.paragraph_format.space_before = Pt(0)
sub.paragraph_format.space_after = Pt(3)
sub.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
r_sub = sub.add_run("Team 15 · Card B3 · Strategy S1 · Catalogue P45 · 22AIE304 Deep Learning (Rev D1)")
r_sub.font.name = "Calibri"
r_sub.font.size = Pt(10)
r_sub.font.bold = True
r_sub.font.color.rgb = RGBColor(80, 80, 80)

auth = doc.add_paragraph()
auth.paragraph_format.space_before = Pt(0)
auth.paragraph_format.space_after = Pt(8)
auth.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
r_auth = auth.add_run("R. Deekith (u4aie24059)      K. Ravi (u4aie24062)      P. Lokesh (u4aie24034)")
r_auth.font.name = "Calibri"
r_auth.font.size = Pt(9.5)

# Abstract box
abs_table = doc.add_table(rows=1, cols=1)
abs_table.alignment = WD_TABLE_ALIGNMENT.CENTER
abs_cell = abs_table.cell(0, 0)
set_cell_background(abs_cell, "F0F4F8")
set_cell_margins(abs_cell, top=100, bottom=100, left=140, right=140)
abs_p = abs_cell.paragraphs[0]
abs_p.paragraph_format.space_before = Pt(0)
abs_p.paragraph_format.space_after = Pt(0)
abs_p.paragraph_format.line_spacing = 1.05
r_abs_b = abs_p.add_run("Abstract— ")
r_abs_b.bold = True
r_abs_b.font.size = Pt(9)
r_abs_b.font.name = "Calibri"
abs_text = ("Published PlantVillage studies report >99% classification accuracy across 38 classes, but rely on random image splits prone to photographic leakage and class pooling. Under Card B3, we examine a leaf-group-disjoint split across 19 eligible classes to answer two questions: (1) which classes achieve usable recall (≥ 0.70) at a 50 leaf-group reference cap, and (2) how recall scales across nested caps of 10, 25, and 50 groups. Using MobileNetV2 with frozen backbones, 1-D profile CNNs, CBAM attention, and an HSV+LBP Random Forest baseline, we show that all 19 classes reach usable recall at the 50-group cap (94.00% test accuracy, macro-F1 0.9406), with 18/19 classes crossing ≥ 0.70 at just 10 groups per class (20 images). The classical baseline performs competitively (90.53% accuracy), while 1-D profiles underperform (66.93%). Attention and fusion provide negligible gains over the reference CNN (w = 0.0 locked).")
r_abs = abs_p.add_run(abs_text)
r_abs.font.size = Pt(9)
r_abs.font.name = "Calibri"
r_abs.font.italic = True

p_space = doc.add_paragraph()
p_space.paragraph_format.space_before = Pt(4)
p_space.paragraph_format.space_after = Pt(0)

# Section 1
add_header("1. Introduction and Research Question", level=1)
add_p("Deep learning models for foliar disease classification report near-perfect test scores on standard benchmarks. However, the standard 80/20 train/test split in the original PlantVillage release [1, 2] randomly partitions photographs rather than individual physical specimens. Because multiple photographs are frequently taken of the same leaf under varied orientations and lighting, naive random splits leak images of identical leaves across partitions, producing artificially optimistic generalization claims. Furthermore, aggregate accuracy pools large, easily separable classes with small, ambiguous classes.")
add_p("Card B3 investigates foliar disease diagnosis under a strict leaf-group-disjoint protocol restricted to the 19 classes with real leaf-group mappings. Card B3 poses two core research questions:", bold_prefix=None)
add_p("At the 50 leaf-group reference cap (100 training images per class), which of the 19 eligible classes achieve usable recall (≥ 0.70) and which do not? Uncertainty is quantified via a 1,000-draw leaf-group bootstrap on the test partition.", bold_prefix="• Core Experiment 1: ")
add_p("How does per-class recall scale across nested training caps of 10, 25, and 50 leaf groups per class (10 ⊂ 25 ⊂ 50), and what is the smallest cap at which each class crosses the usable recall threshold?", bold_prefix="• Core Experiment 2: ")
add_p("To isolate representational and model contributions, we benchmark: (i) a 2-D transfer learning CNN (MobileNetV2 with frozen ImageNet backbone and trained head), (ii) a 1-D Profile CNN operating on horizontal intensity cross-sections (information-loss control), (iii) an HSV+LBP Random Forest classical baseline, (iv) a CBAM attention variant paired with the reference model for ablation, and (v) a two-model fusion combining spatial and profile representations with weight w locked strictly on validation.")

# Section 2
add_header("2. Dataset and Split Methodology", level=1)
add_p("We use the author-released PlantVillage raw/color/ dataset (commit 7f7ecc7e, CC BY-SA 3.0), containing 54,305 color images across 38 classes [1]. Card B3 and Annex D2 establish class eligibility based on physical leaf-map coverage: a physical leaf group is defined by leaf_grouping/leaf-map.json. Exactly 19 classes across 11 crops meet the eligibility criteria (≥ 50 training, ≥ 10 validation, and ≥ 10 test real leaf groups, and ≥ 99% leaf-map coverage).")
add_p("Nineteen classes are excluded: six fully mapped classes fall short on support (< 50 training groups: Apple black rot, Apple cedar rust, Cherry powdery mildew, Peach healthy, Potato healthy, Raspberry healthy), and thirteen classes lack complete leaf maps (< 99% coverage, where fallback IDs group photo crops rather than leaves: all four Corn classes, Grape healthy, Squash powdery mildew, Tomato mosaic virus, Tomato target spot, Strawberry leaf scorch, Tomato healthy, Tomato Septoria, Tomato yellow leaf curl, Tomato late blight).")
add_p("We evaluate on the issued frozen split PlantVillage_color_split.csv (SHA-256 dfca1873…13fe). The issued protocol repairs the published crop leak documented in Annex D2 (243 test images, 187 in Corn healthy) by assigning any leaf ID found on both sides wholly to training. Validation is carved deterministically by sorting leaf IDs by SHA-256 of '22|<leaf_id>' (first ⌊20%⌋). To bound view imbalance, exactly the first 2 images per leaf group are retained across all partitions. The validation partition (746 images / 373 groups) and test partition (750 images / 375 groups) are strictly identical across all training caps. Training caps are nested: Cap 10 (190 groups / 380 images) ⊂ Cap 25 (475 groups / 949 images) ⊂ Cap 50 (950 groups / 1,899 images). Zero leaf groups cross partition boundaries.")

# Section 3
add_header("3. Methodologies", level=1)
add_p("Frozen MobileNetV2 backbone (IMAGENET1K_V1) at 128×128 px, Dropout(0.2) + Linear(1280→19) head (24,339 trainable params, 2,248,211 total). Trained with Adam (lr=1e-3, batch=32, seed=22) under Annex D0 stopping limits (≤30 epochs / ≤30 min wall-clock, early stopping patience 5). Training augmentation: RandomHorizontalFlip().", bold_prefix="A. 2-D Image Model (Reference): ")
add_p("Physically justified cross-section (Handout §4): per-channel horizontal mean intensity profile → 3×128 (384-D signal). Normalized using Cap 50 training mean/std. Three Conv1d blocks (3→64→128→128) + Linear(2048→19), totaling 130,323 trainable params (≤250k cap compliant).", bold_prefix="B. 1-D Profile CNN: ")
add_p("Joint HSV 8×8×8 histogram (512-D) + uniform LBP (P=8, R=1, 10-D) = 522-D feature vector. Random Forest (200 trees, seed 22); maximum depth selected from {10, 20, unrestricted} on validation macro-F1 (unrestricted selected, val macro-F1 = 0.9080).", bold_prefix="C. Classical Baseline (HSV+LBP RF): ")
add_p("Channel Attention (r=16) + Spatial Attention (7×7 conv) inserted before classifier pooling on the 320-channel final residual block (229,237 trainable params). Evaluated at Cap 50 against reference ablation.", bold_prefix="D. CBAM Attention & Ablation: ")
add_p("Probability combination: P_fusion = (1 - w)·P_reference + w·P_profile, w ∈ {0, 0.25, 0.5, 0.75, 1.0}. For w = 0.0, this is identical to the reference model's probabilities. Validation macro-F1 uniquely selects w=0.0 (0.9311 vs 0.9309 at w=0.25, 0.9249 at w=0.5, 0.7058 at w=1.0).", bold_prefix="E. Two-Model Fusion: ")

# Section 4
add_header("4. Validation Results and Methodology Lock", level=1)
add_p("In Phase 3, all hyperparameter, architecture, and fusion decisions were finalized using validation evidence only (N=746 images). Per-class validation support is exactly 32–40 images (16–20 leaf groups) across all 19 classes. Cryptographic hashes of all 5 checkpoints and split files were permanently recorded in results/pre_evaluation_lock_record.json before test evaluation.")

# Table 1: Validation Results
t1 = doc.add_table(rows=8, cols=6)
t1.alignment = WD_TABLE_ALIGNMENT.CENTER
t1_headers = ["Model Condition", "Architecture", "Val Acc", "Val Macro-F1", "Val Macro-Rec", "Val Errors / N"]
for j, h in enumerate(t1_headers):
    c = t1.cell(0, j)
    c.text = h
    set_cell_background(c, "102C57")
    set_cell_margins(c, 50, 50, 80, 80)
    for p in c.paragraphs:
        for r in p.runs:
            r.font.name = "Calibri"; r.font.size = Pt(8.5); r.font.bold = True; r.font.color.rgb = RGBColor(255,255,255)

t1_data = [
    ["MobileNetV2 Ref (Cap 50)", "MobileNetV2 head", "0.9316", "0.9311", "0.9315", "51 / 746"],
    ["MobileNetV2 Cap 10", "MobileNetV2 head", "0.8204", "0.8186", "0.8208", "134 / 746"],
    ["MobileNetV2 Cap 25", "MobileNetV2 head", "0.9182", "0.9171", "0.9182", "61 / 746"],
    ["MobileNetV2 Cap 50 + CBAM", "MobileNetV2 + CBAM", "0.9249", "0.9240", "0.9245", "56 / 746"],
    ["1-D Profile CNN", "3x Conv1d (130k)", "0.7064", "0.7058", "0.7069", "219 / 746"],
    ["HSV + LBP Random Forest", "RF (unrestricted)", "0.9102", "0.9080", "0.9094", "67 / 746"],
    ["Two-Model Fusion (w=0.0)", "Profile + Image Ref", "0.9316", "0.9311", "0.9315", "51 / 746"]
]
for i, row in enumerate(t1_data):
    for j, val in enumerate(row):
        c = t1.cell(i+1, j)
        c.text = val
        set_cell_margins(c, 40, 40, 60, 60)
        if i % 2 == 1: set_cell_background(c, "F7F9FB")
        for p in c.paragraphs:
            for r in p.runs:
                r.font.name = "Calibri"; r.font.size = Pt(8.5)

p_note = doc.add_paragraph()
p_note.paragraph_format.space_before = Pt(2)
p_note.paragraph_format.space_after = Pt(4)
p_note.paragraph_format.line_spacing = 1.05
r_note_b = p_note.add_run("Fusion timing note: ")
r_note_b.font.name = "Calibri"
r_note_b.font.size = Pt(8)
r_note_b.font.italic = True
r_note_b.bold = True
r_note = p_note.add_run("The recorded 0.001 s represents only the probability-array combination operation using pre-computed model outputs. It excludes model inference. Based on the separately measured reference and Profile CNN inference times, the estimated sequential inference-plus-combination time is 5.510 + 0.952 + 0.001 = 6.463 s. This is a derived estimate, not an independently measured end-to-end fusion latency.")
r_note.font.name = "Calibri"
r_note.font.size = Pt(8)
r_note.font.italic = True

p_space2 = doc.add_paragraph()
p_space2.paragraph_format.space_before = Pt(4); p_space2.paragraph_format.space_after = Pt(0)

# Section 5
add_header("5. Controlled Final Test Results", level=1)
add_p("Following pre-evaluation lock verification, each model was evaluated once on the frozen test partition (750 images, 375 leaf groups). Test labels were unblinded solely for post-lock scoring.")

# Table 2: Test Results
t2 = doc.add_table(rows=8, cols=7)
t2.alignment = WD_TABLE_ALIGNMENT.CENTER
t2_headers = ["Model Condition", "Test Acc", "Macro-F1", "Macro-Rec", "Macro-Prec", "Errors / N", "Inference (s)"]
for j, h in enumerate(t2_headers):
    c = t2.cell(0, j)
    c.text = h
    set_cell_background(c, "102C57")
    set_cell_margins(c, 50, 50, 70, 70)
    for p in c.paragraphs:
        for r in p.runs:
            r.font.name = "Calibri"; r.font.size = Pt(8.5); r.font.bold = True; r.font.color.rgb = RGBColor(255,255,255)

t2_data = [
    ["MobileNetV2 Ref (Cap 50)", "0.9400", "0.9406", "0.9408", "0.9428", "45 / 750", "5.510 s"],
    ["MobileNetV2 Cap 10", "0.8493", "0.8504", "0.8513", "0.8520", "113 / 750", "5.511 s"],
    ["MobileNetV2 Cap 25", "0.9293", "0.9302", "0.9303", "0.9328", "53 / 750", "5.943 s"],
    ["MobileNetV2 Cap 50 + CBAM", "0.9400", "0.9405", "0.9408", "0.9421", "45 / 750", "7.291 s"],
    ["1-D Profile CNN", "0.6693", "0.6605", "0.6693", "0.6838", "248 / 750", "0.952 s"],
    ["HSV + LBP Random Forest", "0.9053", "0.9049", "0.9053", "0.9078", "71 / 750", "0.523 s"],
    ["Two-Model Fusion (w=0.0)", "0.9400", "0.9406", "0.9408", "0.9428", "45 / 750", "0.001 s"]
]
for i, row in enumerate(t2_data):
    for j, val in enumerate(row):
        c = t2.cell(i+1, j)
        c.text = val
        set_cell_margins(c, 40, 40, 60, 60)
        if i % 2 == 1: set_cell_background(c, "F7F9FB")
        for p in c.paragraphs:
            for r in p.runs:
                r.font.name = "Calibri"; r.font.size = Pt(8.5)

p_space3 = doc.add_paragraph()
p_space3.paragraph_format.space_before = Pt(4); p_space3.paragraph_format.space_after = Pt(0)

add_header("Core Experiment 1: Usable Recall vs. Support at Reference Cap 50", level=2)
add_p("All 19 eligible classes reach usable recall (≥ 0.70) at the 50-group cap (100 images per class, 99 for Cherry). In 1,000 leaf-group bootstrap draws preserving leaf bundles (seed 22), all 19 classes maintain their 95% confidence interval lower bound strictly above 0.70 (CI_lo ≥ 0.725). Usable recall is not merely a point estimate; it is statistically guaranteed under physical leaf sampling.")

add_header("Core Experiment 2: Nested Caps Progression", level=2)
add_p("At Cap 10 (10 groups / 20 images per class), 18 of the 19 classes already exceed usable recall (point recalls 0.725–1.000). Exactly one class (Tomato early blight) falls below 0.70 at Cap 10 (recall = 0.6000, 95% CI [0.425, 0.775]), but crosses the threshold at Cap 25 (recall = 0.8250, 95% CI [0.650, 0.975]). By Cap 25 (50 images per class), 100% of eligible classes reach usable recall.")

# Table 3: Core Experiments 1 & 2 Table
t3 = doc.add_table(rows=20, cols=6)
t3.alignment = WD_TABLE_ALIGNMENT.CENTER
t3_headers = ["Class Name", "Crop", "Cap 10 (95% CI)", "Cap 25 (95% CI)", "Cap 50 (95% CI)", "Smallest Cap ≥ 0.70"]
for j, h in enumerate(t3_headers):
    c = t3.cell(0, j)
    c.text = h
    set_cell_background(c, "102C57")
    set_cell_margins(c, 40, 40, 60, 60)
    for p in c.paragraphs:
        for r in p.runs:
            r.font.name = "Calibri"; r.font.size = Pt(8); r.font.bold = True; r.font.color.rgb = RGBColor(255,255,255)

t3_data = [
    ["Apple___Apple_scab", "Apple", "0.800 [0.65, 0.90]", "0.900 [0.80, 0.98]", "0.950 [0.88, 1.00]", "Cap 10 (20 imgs)"],
    ["Apple___healthy", "Apple", "0.875 [0.73, 1.00]", "0.850 [0.70, 0.98]", "0.925 [0.85, 1.00]", "Cap 10 (20 imgs)"],
    ["Blueberry___healthy", "Blueberry", "0.925 [0.85, 1.00]", "0.975 [0.93, 1.00]", "0.975 [0.93, 1.00]", "Cap 10 (20 imgs)"],
    ["Cherry___healthy", "Cherry", "1.000 [1.00, 1.00]", "1.000 [1.00, 1.00]", "1.000 [1.00, 1.00]", "Cap 10 (20 imgs)"],
    ["Grape___Black_rot", "Grape", "0.725 [0.58, 0.88]", "0.925 [0.85, 1.00]", "0.900 [0.80, 0.98]", "Cap 10 (20 imgs)"],
    ["Grape___Esca", "Grape", "0.875 [0.73, 1.00]", "0.875 [0.75, 0.98]", "0.925 [0.80, 1.00]", "Cap 10 (20 imgs)"],
    ["Grape___Leaf_blight", "Grape", "0.975 [0.93, 1.00]", "0.975 [0.93, 1.00]", "1.000 [1.00, 1.00]", "Cap 10 (20 imgs)"],
    ["Orange___Haunglongbing", "Orange", "0.900 [0.78, 1.00]", "0.950 [0.85, 1.00]", "0.950 [0.85, 1.00]", "Cap 10 (20 imgs)"],
    ["Peach___Bacterial_spot", "Peach", "0.850 [0.73, 0.95]", "0.925 [0.80, 1.00]", "0.975 [0.93, 1.00]", "Cap 10 (20 imgs)"],
    ["Pepper___Bacterial_spot", "Pepper", "0.775 [0.63, 0.90]", "0.950 [0.88, 1.00]", "0.875 [0.75, 0.98]", "Cap 10 (20 imgs)"],
    ["Pepper___healthy", "Pepper", "0.850 [0.73, 0.95]", "0.950 [0.85, 1.00]", "0.975 [0.93, 1.00]", "Cap 10 (20 imgs)"],
    ["Potato___Early_blight", "Potato", "0.950 [0.88, 1.00]", "0.975 [0.93, 1.00]", "0.975 [0.93, 1.00]", "Cap 10 (20 imgs)"],
    ["Potato___Late_blight", "Potato", "0.750 [0.55, 0.90]", "0.877 [0.78, 0.95]", "0.850 [0.73, 0.95]", "Cap 10 (20 imgs)"],
    ["Soybean___healthy", "Soybean", "0.950 [0.88, 1.00]", "0.975 [0.93, 1.00]", "0.950 [0.88, 1.00]", "Cap 10 (20 imgs)"],
    ["Strawberry___healthy", "Strawberry", "1.000 [1.00, 1.00]", "1.000 [1.00, 1.00]", "1.000 [1.00, 1.00]", "Cap 10 (20 imgs)"],
    ["Tomato___Bacterial_spot", "Tomato", "0.750 [0.58, 0.93]", "0.850 [0.72, 0.95]", "0.900 [0.80, 0.98]", "Cap 10 (20 imgs)"],
    ["Tomato___Early_blight", "Tomato", "0.600 [0.43, 0.78]", "0.825 [0.65, 0.98]", "0.875 [0.75, 0.98]", "Cap 25 (50 imgs)"],
    ["Tomato___Leaf_Mold", "Tomato", "0.800 [0.65, 0.93]", "1.000 [1.00, 1.00]", "0.950 [0.88, 1.00]", "Cap 10 (20 imgs)"],
    ["Tomato___Spider_mites", "Tomato", "0.825 [0.70, 0.93]", "0.900 [0.80, 0.98]", "0.925 [0.85, 1.00]", "Cap 10 (20 imgs)"]
]
for i, row in enumerate(t3_data):
    for j, val in enumerate(row):
        c = t3.cell(i+1, j)
        c.text = val
        set_cell_margins(c, 30, 30, 50, 50)
        if i % 2 == 1: set_cell_background(c, "F7F9FB")
        for p in c.paragraphs:
            for r in p.runs:
                r.font.name = "Calibri"; r.font.size = Pt(7.5)

p_space4 = doc.add_paragraph()
p_space4.paragraph_format.space_before = Pt(4); p_space4.paragraph_format.space_after = Pt(0)

add_header("1,000-Draw Paired Bootstrap Contrasts", level=2)
add_p("Paired test bootstrap differences against MobileNetV2 Reference Cap 50 confirm:", bold_prefix=None)
add_p("image_cap10 vs Reference Cap 50: Δ = -0.0900 (95% CI: [-0.1158, -0.0658], significant). Performance drops by 9.0 percentage points when moving from 50 to 10 leaf groups.", bold_prefix="• ")
add_p("image_cap25 vs Reference Cap 50: Δ = -0.0106 (95% CI: [-0.0263, +0.0053], not significant). Cap 25 performance is statistically indistinguishable from Cap 50.", bold_prefix="• ")
add_p("image_cap50_cbam vs Reference Cap 50: Δ = +0.0002 (95% CI: [-0.0132, +0.0132], not significant). Attention ablation confirms CBAM yields zero measurable performance change.", bold_prefix="• ")
add_p("profile_cnn vs Reference Cap 50: Δ = -0.2723 (95% CI: [-0.3092, -0.2355], significant). 1-D profile representation suffers a severe 27.2 percentage point deficit.", bold_prefix="• ")
add_p("hsv_lbp_rf_baseline vs Reference Cap 50: Δ = -0.0357 (95% CI: [-0.0601, -0.0118], significant). The classical baseline is strong (90.53%), trailing the deep model by only 3.57%.", bold_prefix="• ")

# Section 6
add_header("6. Error Analysis and Visualizations", level=1)
add_p("The confusion matrix for MobileNetV2 Reference (Figure 1) shows 45 total errors across 750 images. Misclassifications occur primarily between Solanaceae foliar speckling (Pepper bacterial spot vs Tomato bacterial spot) and early vs late blight lesions. The 1-D Profile CNN (Figure 2) suffered 248 errors, failing catastrophically on classes defined by localized necrotic spots (Grape black rot recall 0.250, Potato late blight recall 0.250).")

# Figures table
fig_table = doc.add_table(rows=1, cols=2)
fig_table.alignment = WD_TABLE_ALIGNMENT.CENTER
cell_l, cell_r = fig_table.cell(0, 0), fig_table.cell(0, 1)
set_cell_margins(cell_l, 40, 40, 40, 40)
set_cell_margins(cell_r, 40, 40, 40, 40)

cm_ref_path = str(RESULTS / "reference_cap50_test_confusion_matrix.png")
cm_prof_path = str(RESULTS / "profile_cnn_test_confusion_matrix.png")
if os.path.exists(cm_ref_path):
    p_img1 = cell_l.paragraphs[0]
    p_img1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img1.add_run().add_picture(cm_ref_path, width=Inches(3.2))
    p_cap1 = cell_l.add_paragraph()
    p_cap1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_c1 = p_cap1.add_run("Fig. 1: Test Confusion Matrix — MobileNetV2 Ref (45 errors)")
    r_c1.font.size = Pt(8); r_c1.font.name = "Calibri"; r_c1.font.italic = True

if os.path.exists(cm_prof_path):
    p_img2 = cell_r.paragraphs[0]
    p_img2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img2.add_run().add_picture(cm_prof_path, width=Inches(3.2))
    p_cap2 = cell_r.add_paragraph()
    p_cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_c2 = p_cap2.add_run("Fig. 2: Test Confusion Matrix — 1-D Profile CNN (248 errors)")
    r_c2.font.size = Pt(8); r_c2.font.name = "Calibri"; r_c2.font.italic = True

p_space5 = doc.add_paragraph()
p_space5.paragraph_format.space_before = Pt(4); p_space5.paragraph_format.space_after = Pt(0)

# Section 7
add_header("7. Runtime Reconciliation and Budget", level=1)
add_p("All experiments were executed on a single host (Intel i5-1235U, 12 threads, 7.42 GB RAM). Annex D0 bounds the entire required programme to ≤ 24.0 elapsed hours on a reference 6-core machine. Total measured wall-clock execution time across all preprocessing, completed fits, inference passes, and bootstrap evaluations was 2,023.6 s (33.73 minutes = 0.562 hours), consuming only 2.3% of the allowable budget.")

t4 = doc.add_table(rows=7, cols=5)
t4.alignment = WD_TABLE_ALIGNMENT.CENTER
t4_headers = ["Compute Stage", "Type", "Wall Time (s)", "Aggregate CPU (s)", "Budget Role"]
for j, h in enumerate(t4_headers):
    c = t4.cell(0, j)
    c.text = h
    set_cell_background(c, "102C57")
    set_cell_margins(c, 40, 40, 60, 60)
    for p in c.paragraphs:
        for r in p.runs:
            r.font.name = "Calibri"; r.font.size = Pt(8); r.font.bold = True; r.font.color.rgb = RGBColor(255,255,255)

t4_data = [
    ["Dataset Acquisition", "External / Sunk", "≈ 3,600 s (est.)", "N/A", "Sparse git clone (815 MiB)"],
    ["Preprocessing & Splits", "Measured Pre-train", "26.0 s", "32.1 s", "Split generation & feature ext."],
    ["Completed Neural Fits (5)", "Measured Training", "1,945.8 s", "10,259.9 s", "Cap10, Cap25, Cap50, CBAM, Profile"],
    ["Classical RF Baseline Fit", "Measured Training", "7.9 s", "15.2 s", "200 trees, 3 depths on val"],
    ["Scored Test Inference (7)", "Measured Test", "25.7 s", "58.4 s", "750 images across all models"],
    ["1,000-Draw Test Bootstrap", "Measured Eval", "1.4 s", "1.4 s", "Leaf-group resample (733 draws/s)"]
]
for i, row in enumerate(t4_data):
    for j, val in enumerate(row):
        c = t4.cell(i+1, j)
        c.text = val
        set_cell_margins(c, 30, 30, 50, 50)
        if i % 2 == 1: set_cell_background(c, "F7F9FB")
        for p in c.paragraphs:
            for r in p.runs:
                r.font.name = "Calibri"; r.font.size = Pt(8)

p_space6 = doc.add_paragraph()
p_space6.paragraph_format.space_before = Pt(4); p_space6.paragraph_format.space_after = Pt(0)

# Section 8
add_header("8. Limitations", level=1)
add_p("PlantVillage leaves are excised and photographed against uniform laboratory backgrounds. While leaf-group splitting resolves specimen leakage, laboratory imagery does not test resilience to cluttered field backgrounds or variable canopy illumination.", bold_prefix="1. Lab Setting vs. Field Imagery: ")
add_p("Thirteen classes lacking physical leaf maps and six rare classes (< 50 groups) were excluded per Annex D2. Results cannot be extrapolated to excluded classes.", bold_prefix="2. Supported-Universe Boundary: ")
add_p("All neural models were trained under pinned seed 22. Leaf-group bootstrap intervals evaluate test sampling variability but not optimization stochasticity.", bold_prefix="3. Single-Seed Protocol: ")

# Section 9
add_header("9. Conclusion", level=1)
add_p("Under a leak-free leaf-group protocol, all 19 eligible PlantVillage classes achieve usable recall (≥ 0.70) at the 50-group cap (94.00% accuracy, macro-F1 0.9406), with 95% bootstrap lower bounds exceeding 0.70 across every class. Data efficiency is remarkably high: 18/19 classes cross usable recall with only 10 leaf groups (20 images), and all 19 cross by 25 groups (50 images), with paired bootstrap testing confirming no statistically significant difference between Cap 25 and Cap 50. The classical HSV+LBP baseline achieves strong performance (90.53%), while 1-D profile representation causes catastrophic loss of discriminative texture (66.93%). CBAM attention and probability fusion offer negligible gains over the transfer-learning CNN.")

# Section 10
add_header("10. Team Contributions", level=1)
add_p("Led data acquisition, split reproduction and partition integrity verification, dataset manifest creation, pre-evaluation methodology lock records, and final documentation reconciliation. Reviewed model training scripts.", bold_prefix="• P. Lokesh (bl.sc.u4aie24034 / u4aie24034): ")
add_p("Led exploratory data analysis (EDA), implementation of the HSV + LBP feature extraction pipeline, Random Forest depth selection experiments, and error analysis. Reviewed profile CNN implementation.", bold_prefix="• R. Deekith (bl.sc.u4aie24059 / u4aie24059): ")
add_p("Led implementation of the PyTorch MobileNetV2 reference training pipeline, CBAM attention module integration, 1-D profile CNN architecture, and the 1,000-draw leaf-group bootstrap sampling procedure. Reviewed split protocols.", bold_prefix="• K. Ravi (bl.sc.u4aie24062 / u4aie24062): ")

# Section 11
add_header("11. Reproducibility Appendix", level=1)
add_p("Linux 6.19 (Fedora 44 x86_64), Python 3.14.3, torch==2.15.0+cpu, torchvision==0.29.2+cpu, numpy==2.2.6, scikit-learn==1.7.0, Pillow==12.3.0. Hardware: Intel Core i5-1235U (12 threads), 7.42 GB RAM, CPU-only. Seed: 22 pinned across all modules.", bold_prefix="Environment: ")
add_p("PlantVillage_color_split.csv (dfca1873…13fe), reference_best_ckpt.pt (11c86371…24f5), image_cap10_best_ckpt.pt (49cb59dc…476e), image_cap25_best_ckpt.pt (839f0249…6346), image_cap50_cbam_best_ckpt.pt (c32a3f0a…14c6), profile_cnn_best_ckpt.pt (9a5e917f…c50b).", bold_prefix="Pinned Checksums: ")

# Section 12
add_header("12. References", level=1)
refs = [
    "[1] D. P. Hughes and M. Salathé, \"An open access repository of images for identification of plant diseases,\" arXiv:1511.08060, 2015.",
    "[2] S. P. Mohanty, D. P. Hughes, and M. Salathé, \"Using deep learning for image-based plant disease detection,\" Frontiers in Plant Science, vol. 7, p. 1419, 2016. doi: 10.3389/fpls.2016.01419.",
    "[3] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, \"CBAM: Convolutional block attention module,\" in Proc. ECCV, 2018, pp. 3–19.",
    "[4] A. Howard et al., \"MobileNets: Efficient convolutional neural networks for mobile vision applications,\" arXiv:1704.04861, 2017.",
    "[5] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, \"MobileNetV2: Inverted residuals and linear bottlenecks,\" in Proc. CVPR, 2018, pp. 4510–4520.",
    "[6] M. Brahimi, K. Boukhalfa, and A. Moussaoui, \"Deep learning for plant diseases: detection and saliency map visualisation,\" in HCI and Knowledge Discovery, Springer, 2017, pp. 93–101.",
    "[7] K. P. Ferentinos, \"Deep learning models for plant disease detection and diagnosis,\" Computers and Electronics in Agriculture, vol. 145, pp. 311–318, 2018.",
    "[8] P. Tm, A. Pranathi, K. SaiAshritha, N. B. Chittireddy, and R. Pooja, \"Tomato leaf disease detection using convolutional neural networks,\" in Proc. ICACCI, 2018, pp. 1–6.",
    "[9] J. Sun, W. Tan, H. Mao, X. Wu, Y. Chen, and L. Wang, \"Identification of green apple defect based on cross-entropy thresholding and deep learning,\" IEEE Access, vol. 8, pp. 33679–33688, 2020.",
    "[10] F. Chollet, Deep Learning with Python. Manning Publications, 2018.",
    "[11] L. Breiman, \"Random forests,\" Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.",
    "[12] T. Ojala, M. Pietikäinen, and T. Mäenpää, \"Multiresolution gray-scale and rotation invariant texture classification with local binary patterns,\" IEEE TPAMI, vol. 24, no. 7, pp. 971–987, 2002.",
    "[13] X. Cheng, Y. Zhang, Y. Chen, Y. Wu, and Y. Yue, \"Pest and disease identification of several crops using different image processing techniques,\" J. Phys.: Conf. Ser., vol. 1651, p. 012074, 2020."
]
for r_text in refs:
    p_ref = doc.add_paragraph()
    p_ref.paragraph_format.space_before = Pt(0)
    p_ref.paragraph_format.space_after = Pt(2)
    p_ref.paragraph_format.line_spacing = 1.05
    p_ref.paragraph_format.left_indent = Inches(0.25)
    p_ref.paragraph_format.first_line_indent = Inches(-0.25)
    r = p_ref.add_run(r_text)
    r.font.name = "Calibri"
    r.font.size = Pt(8)

docx_path = HERE / "Team15_B3_Final_Report.docx"
doc.save(docx_path)
print(f"Saved DOCX: {docx_path}")

# Convert to PDF using LibreOffice or Word fallback
pdf_path = HERE / "Team15_B3_Final_Report.pdf"
converted = False
try:
    cmd = ["soffice", "--headless", "--convert-to", "pdf", str(docx_path), "--outdir", str(HERE)]
    print("Attempting LibreOffice conversion to PDF...")
    subprocess.run(cmd, check=True, capture_output=True)
    converted = True
    print(f"Generated PDF via LibreOffice: {pdf_path}")
except Exception as e:
    print(f"LibreOffice conversion unavailable ({e}), trying Microsoft Word COM automation...")

if not converted:
    import win32com.client
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    try:
        doc_obj = word.Documents.Open(str(docx_path.resolve()))
        doc_obj.SaveAs2(str(pdf_path.resolve()), FileFormat=17) # 17 = wdFormatPDF
        doc_obj.Close()
        converted = True
        print(f"Generated PDF via Microsoft Word COM: {pdf_path}")
    finally:
        word.Quit()
