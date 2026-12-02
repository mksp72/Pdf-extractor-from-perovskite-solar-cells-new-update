# December 2026 consolidated update — unassigned J–V evidence

## Changed

- `source_device_identity.reconcile`: a source-consistent J–V quartet whose device identity cannot be uniquely established is now reported to **every stability-tested row of that publication as publication-scoped evidence**. The status `UNMATCHED_VALID_JV_AVAILABLE_REVIEW`, candidate IDs, number of valid quartets, and the original source excerpts and values are retained. The candidate cannot be mistaken for an authenticated row-level assignment.
- `perovskite_onefile_final.write_excel`: adds `Unassigned_JV_evidence`, an auditable long-form sheet saved **before** the exporter quarantines invalid OCR labels. Candidates cannot vanish merely because the first publication row is invalid. The new sheet is not part of the ML model input.
- No publication identifier, known efficiency, chemical-specific correction, or arbitrary candidate-to-row ordering is embedded in the code.

## Interpretation

`pce0`, `voc0`, `jsc0`, and `ff0` continue to contain only measurements with defensible identity links. `publication_jv_evidence_status` means the paper contains a usable source quartet, **not** that its quartet can be assigned to that specific device. To obtain a source-matched record, resolve the device's legend/caption/architecture in the original document. Never copy a publication-level candidate into primary ML fields merely because the row is otherwise empty.

## Verified

- In `22.pdf`, two valid quartets with PCEs 18.78% and 21.31% are retained for review across six OCR-labeled stability rows; zero were incorrectly marked verified.
- The complete Excel writer creates a dedicated unassigned-JV sheet and saves the candidate even when the first row is a non-device plot condition quarantined by the exporter.
- Full current tests: 80 passed.

## Not claimed

This update is evidence-preservation and reporting, not a guarantee of matching device identities or filling every blank primary J–V field. The ~90-paper dataset was not rerun.
