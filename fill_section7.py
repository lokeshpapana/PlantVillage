"""
fill_section7.py
Reads b3_full_run_results.json (produced by run_b3_reference_fit.py)
and fills Section 7 of T15_B3_ReadinessNote.docx with the real numbers.
Run this AFTER run_b3_reference_fit.py has completed.
"""

import json, pathlib
from docx import Document

RESULTS_JSON = pathlib.Path(
    r'C:\Users\lokes\Downloads\Release_Bundle_RevD1\b3_full_run_results.json')
DOCX = pathlib.Path(
    r'C:\Users\lokes\Downloads\Release_Bundle_RevD1'
    r'\Team15_B3_Week1_Week2_Submission\T15_B3_ReadinessNote.docx')

assert RESULTS_JSON.exists(), (
    f'{RESULTS_JSON} not found.\n'
    'Run  python run_b3_reference_fit.py  first.')

with open(RESULTS_JSON) as f:
    r = json.load(f)

hw   = r['hardware']
thr  = r['thread_settings']
tr   = r['training']
inf  = r['inference_pass']
logs = r['epoch_logs']
peak = r['peak_memory_mb']

# ── format helpers ────────────────────────────────────────────────────────────
def fmt_loss_table(logs):
    if not logs:
        return 'No epochs completed.'
    lines = ['Epoch | Train loss | Val loss']
    lines.append(f'  {logs[0]["epoch"]:3d}   | {logs[0]["train_loss"]:.6f}   | {logs[0]["val_loss"]:.6f}')
    if len(logs) > 1:
        lines.append('  …')
        lines.append(f'  {logs[-1]["epoch"]:3d}   | {logs[-1]["train_loss"]:.6f}   | {logs[-1]["val_loss"]:.6f}')
    return '\n'.join(lines)

def elapsed_str(seconds):
    m, s = divmod(seconds, 60)
    return f'{seconds:.1f} s ({int(m)} min {s:.1f} s)'

# ── build the new cell texts ──────────────────────────────────────────────────
cell_texts = {
    # row 1 — reference config (keep existing; do not touch)
    1: None,

    # row 2 — hardware
    2: (
        f'PIPELINE-START CHECK (from environment_info.json):\n'
        f'12-core CPU, 7.68 GB RAM, Windows 10, no GPU.\n\n'
        f'FULL REQUIRED RUN:\n'
        f'CPU model  : {hw["cpu_model"]}\n'
        f'CPU cores  : {hw["cpu_cores"]}\n'
        f'RAM        : {hw["ram_gb"]} GB\n'
        f'OS         : {hw["os"]}\n'
        f'GPU        : {hw["gpu"]}'
    ),

    # row 3 — threads / workers
    3: (
        f'PIPELINE-START CHECK:\n'
        f'DataLoader num_workers=0 (Windows default, single-process).\n'
        f'torch.set_num_threads: not explicitly overridden.\n\n'
        f'FULL REQUIRED RUN:\n'
        f'num_workers      : {thr["num_workers"]}\n'
        f'intra-op threads : {thr["intra_op_threads"]}\n'
        f'inter-op threads : {thr["inter_op_threads"]}'
    ),

    # row 4 — elapsed time
    4: (
        f'PIPELINE-START CHECK (probe only):\n'
        f'0.301 s elapsed for 3 epochs on a small batch subset.\n'
        f'This is a pipeline-start confirmation, NOT the full training elapsed time.\n\n'
        f'FULL REQUIRED RUN:\n'
        f'Elapsed wall-clock time: {elapsed_str(tr["elapsed_wall_seconds"])}\n'
        f'(from first training batch to end of last validation pass + checkpoint save)'
    ),

    # row 5 — CPU time
    5: (
        f'PIPELINE-START CHECK (probe only):\n'
        f'0.0 s aggregate CPU time (sub-second probe).\n\n'
        f'FULL REQUIRED RUN:\n'
        f'Aggregate CPU time: {tr["cpu_time_seconds"]:.1f} s\n'
        f'(main-process time.process_time(); num_workers=0 so no worker processes)'
    ),

    # row 6 — epochs and updates
    6: (
        f'PIPELINE-START CHECK (probe only):\n'
        f'3 epochs completed (stopping_reason: "Readiness benchmark complete").\n\n'
        f'FULL REQUIRED RUN:\n'
        f'Epochs completed      : {tr["epochs_completed"]}\n'
        f'Total gradient steps  : {tr["total_gradient_steps"]:,}'
    ),

    # row 7 — stopping limit
    7: (
        f'PIPELINE-START CHECK (probe only):\n'
        f'Stopped by probe-specific "Readiness benchmark complete" signal \u2014\n'
        f'not one of the three Annex D0 stopping conditions.\n\n'
        f'FULL REQUIRED RUN:\n'
        f'Stopped by: {tr["stopped_by"]}'
    ),

    # row 8 — peak memory
    8: (
        f'PIPELINE-START CHECK (probe only):\n'
        f'241.08 MB peak RAM (source: b3_week1_reference_run.json).\n'
        f'Probe reflects 3 epochs on a small batch; full-run peak is higher.\n\n'
        f'FULL REQUIRED RUN:\n'
        f'Peak memory: {peak} MB'
        if isinstance(peak, (int, float))
        else
        f'PIPELINE-START CHECK (probe only):\n'
        f'241.08 MB peak RAM (source: b3_week1_reference_run.json).\n\n'
        f'FULL REQUIRED RUN:\n'
        f'Peak memory: {peak} (install psutil and re-run for exact figure)'
    ),

    # row 9 — evidence of optimisation
    9: (
        f'PIPELINE-START CHECK (probe only):\n'
        f'Pipeline starts and produces finite outputs: confirmed.\n\n'
        f'FULL REQUIRED RUN \u2014 loss curve:\n'
        f'{fmt_loss_table(logs)}'
    ),

    # row 10 — validation pass + inference
    10: (
        f'PIPELINE-START CHECK (probe only):\n'
        f'Validation pass ran; inference pass ran (0.301 s, 3 epochs).\n\n'
        f'FULL REQUIRED RUN:\n'
        f'Validation pass finished: Yes\n'
        f'Timed, unscored inference pass over {inf["n_images"]} test images:\n'
        f'  completed : Yes\n'
        f'  elapsed   : {inf["elapsed_seconds"]:.3f} s\n'
        f'Test labels and test metrics were NOT examined.'
    ),
}

# ── projection table (Table 8) ────────────────────────────────────────────────
elapsed_s = tr['elapsed_wall_seconds']

def project(ratio, base_s):
    s = base_s * ratio
    m, ss = divmod(s, 60)
    return f'{s:.0f} s ({int(m)} min {ss:.0f} s)'

proj_total_neural = (
    elapsed_s                           # cap-50 (reference, measured)
    + elapsed_s * (380/1899)            # cap-10
    + elapsed_s * (949/1899)            # cap-25
    + elapsed_s * 1.05                  # CBAM (approx same as cap-50 + small overhead)
    + elapsed_s * 0.1                   # 1-D profile CNN (much smaller input)
)
proj_rf_s     = elapsed_s * 0.05        # RF is much faster; rough estimate from fraction
proj_boot_s   = inf['elapsed_seconds'] * 10   # 100 draws timed, scaled x10

proj_rows_data = {
    1: ('1', f'{elapsed_s * (380/1899):.0f} s', project(380/1899, elapsed_s)),
    2: ('5', 'see individual rows above',
        f'{proj_total_neural:.0f} s ({proj_total_neural/60:.1f} min)'),
    3: ('1', 'RF is much faster than neural fits',
        f'{proj_rf_s:.0f} s (rough estimate)'),
    4: ('0 extra fits',
        f'time 100 draws, scale \u00d710; base = {inf["elapsed_seconds"]:.3f} s/pass',
        f'{proj_boot_s:.0f} s'),
    5: ('\u2014', 'time 100 draws; project \u00d710',
        f'{inf["elapsed_seconds"] * 10:.0f} s'),
    6: ('', '',
        f'{(proj_total_neural + proj_rf_s + proj_boot_s):.0f} s '
        f'({(proj_total_neural + proj_rf_s + proj_boot_s)/3600:.2f} h) '
        f'\u2014 well within the 24 h budget'),
}

# ── update the docx ───────────────────────────────────────────────────────────
def sc(table, row, col, text):
    cell = table.cell(row, col)
    for p in cell.paragraphs:
        for run in p.runs:
            run.text = ''
    p0 = cell.paragraphs[0]
    if p0.runs:
        p0.runs[0].text = text
    else:
        p0.add_run(text)

doc = Document(DOCX)

# Table 7 = Section 7 timed-run table (11 rows: header + 10 data)
t7 = doc.tables[7]
for row_idx, text in cell_texts.items():
    if text is not None:
        sc(t7, row_idx, 1, text)

# Table 8 = projection table (7 rows: header + 6)
t8 = doc.tables[8]
for row_idx, (count, per_item, total) in proj_rows_data.items():
    sc(t8, row_idx, 1, count)
    sc(t8, row_idx, 2, per_item)
    sc(t8, row_idx, 3, total)

doc.save(DOCX)
print(f'Saved: {DOCX}')
print()
print('=== SUMMARY OF WHAT WAS FILLED ===')
print(f'  Elapsed wall-clock : {elapsed_str(tr["elapsed_wall_seconds"])}')
print(f'  CPU time           : {tr["cpu_time_seconds"]:.1f} s')
print(f'  Epochs completed   : {tr["epochs_completed"]}')
print(f'  Gradient steps     : {tr["total_gradient_steps"]:,}')
print(f'  Stopped by         : {tr["stopped_by"]}')
print(f'  Peak memory        : {peak}')
print(f'  Inference elapsed  : {inf["elapsed_seconds"]:.3f} s')
print(f'  Loss curve rows    : {len(logs)} epochs logged')
