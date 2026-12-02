# Perovskite Extractor — Consolidated Release 2026.12 (identity-audited)

This directory **replaces the series of old version folders**. Keep just this
folder for new runs, plus your source PDFs, outputs and OCR cache. You do not
need to unzip older versions into the working directory.

## Run (Windows CMD, after selecting your project's .venv interpreter)

```cmd
cd "C:\Users\masou\$HOME\Documents\Perovskite_ML\Perovskite_Extractor"
"..\.venv\Scripts\python.exe" -m pip install -r requirements.txt
"..\.venv\Scripts\python.exe" perovskite_onefile_final.py --pdf-dir "C:\Papers" --output "C:\Results\Perovskite_ML_dataset.xlsx"
```

The published command-line arguments are unchanged. Existing spreadsheets are
not edited unless you explicitly choose their path for `--output`.

## Changes in this release

- `source_device_identity.py` is a new publication-local J–V identity resolver.
  It uses exact labels, explicit aliases defined in the article, or a uniquely
  named device in the same measured-J–V clause. It never uses DOI, filename,
  assumed PCE ranking, short-substring match, or order of sample appearance.
- It checks active area, architecture, physical J–V closure, source conflicts,
  and existing measured cells before filling any field.
- It retains unassigned complete source measurements in a publication-scoped
  evidence ledger (`unassigned_source_device_evidence_json`) instead of
  blindly assigning them or duplicating large blobs across every device row.
- The final reconciliation is integrated after other PDF source and graph
  readers, and before the device-centered Excel exporter.
- Text collection from identical, unchanged PDFs is cached within a process
  (8 PDFs maximum) to avoid re-opening pages across repeated recovery passes.
- All previous stability algorithms and their long-form experiment export are
  retained; source-label quarantine continues to preserve experiment records.

## Real-PDF regression observations

Five provided articles were parsed. The bounded text reader recovered 8
physical J–V quartets; the source-identity stage could uniquely match the
Double-side and DBDA examples and correctly keep several other examples
unassigned. Repeated DC-TMPS entries require **active area** in the device
row to decide among distinct measurements. The original 90-paper workbook's
invalid labels and missing J–V values are **not all fixed** by this release.
The workbook audit added zero safely fillable JV fields from the five source
papers because already-matched records were populated and remaining labels
were ambiguous or OCR-corrupted. No data are silently guessed.

## Verify

```cmd
"..\.venv\Scripts\python.exe" -m pip install pytest
"..\.venv\Scripts\python.exe" -m pytest -q
"..\.venv\Scripts\python.exe" certify_source_independence.py
"..\.venv\Scripts\python.exe" perovskite_onefile_final.py --help
```

77 tests passed in the build environment. The static source scan checked 79
production modules and found zero known DOI/device-fingerprint literals. This
is not a certificate of universal PDF recognition or a 90-paper production
regression. Both goals require a full batch run and source-level QA.

## Manage previous versions

You may archive/delete previously extracted *program folders* after verifying
this new directory starts successfully. Keep your original research PDFs,
existing output spreadsheets, logs and `.psc_ocr_cache` until the new batch
has been validated. Avoid mixing older modules into this folder.

## NEW: same-publication stability/J–V trace-colour fallback

When source-text identities do not connect a digitized J–V trace with a
stability-tested device, `source_color_jv_link.py` now examines the retained
stability legend colour (`stability_legend_color` or `source_device_color`)
and the graph digitizer's physically validated `PHYSICS` trace colour.

It fills a **complete missing** PCE/Voc/Jsc/FF quartet only when:

1. Both colour observations occur in the same main paper / matched supplement.
2. The colour belongs to exactly one stability-category row.
3. Exactly one distinct source J–V graph panel carries the colour.
4. The complete J–V quartet is physically self-consistent.
5. The local J–V legend has not already identified that trace as a different device.
6. The target row has no existing photovoltaic parameters (no mixing).

Colour-only matching across distinct figures is **not proof** of device
identity. Each resulting row is marked `COLOR_ONLY_UNIQUE_MATCH_REVIEW`, has
`color_jv_confidence=PROVISIONAL_COLOR_ONLY`, and every filled field retains
`GRAPH_COLOR_FALLBACK_REVIEW` provenance. Review these rows before using them
as verified ML training measurements. The fallback refuses conflicting and
repeated colours rather than guessing by colour ordering or PCE ranking.

All rules are generic; there are no DOI, paper-title, material-formula, or
expected-PCE constants. The fall-back stage runs after the main J–V graph
reader and before the device-centric exporter. Its console summary is
`STABILITY_JV_COLOR_FALLBACK`.

The full-suite unit-test run has 88 passing tests including eight targeted
colour-match tests. A full multi-PDF end-to-end rerun with confirmed stability
and J–V colour ground truth has **not** been completed; use the status flags
and full `JV_graph_diagnostics` to review matches.
