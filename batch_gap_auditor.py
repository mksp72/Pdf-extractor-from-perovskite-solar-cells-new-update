"""Source-independent per-row diagnostics for missing J-V and stability fields.

Does not infer numerical PV measurements and cannot turn OCR evidence into
validated device measurements. Designed for all papers in a run, not a DOI list.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import csv,json,re

FIELDS=('pce0','voc0','jsc0','ff0')
COLS=('source_file','device_category','architecture','missing_pv_fields',
      'stage_failure','graph_candidates_attached','stability_trace_count',
      'unresolved_stability_protocols','audit_evidence')


def _canon(path):
    return re.sub(r'\s*\(\d+\)(?=\.pdf$)','',Path(str(path or '')).name,
                  flags=re.I).casefold()


def audit(rows,audit_dir):
    records=defaultdict(list)
    for p in Path(audit_dir).glob('*_jv_graph_diagnostics.csv'):
        try:
            with p.open(encoding='utf-8-sig',newline='') as f:
                for r in csv.DictReader(f):records[_canon(r.get('source_file'))].append(r)
        except (OSError,UnicodeError,csv.Error):pass
    results=[]
    for row in rows:
        missing=[k for k in FIELDS if row.get(k) is None]
        try:traces=json.loads(row.get('stability_data_json') or '[]')
        except (ValueError,TypeError):traces=[]
        if not isinstance(traces,list):traces=[]
        unresolved=[str(s.get('figure') or '')+':'+str(s.get('protocol') or '') for s in traces
                    if not re.match(r'^ISOS-(?:D|L|LC|O|T|V)-[123]I?$',
                                    str(s.get('protocol') or ''))]
        pdf=row.get('pdf_file') or row.get('source_pdf') or ''
        source=_canon(pdf)
        diag=records.get(source,[])
        stages={r.get('stage')+':'+r.get('status','') for r in diag if r.get('stage')}
        try:candidates=json.loads(row.get('adaptive_jv_candidates_json') or '[]')
        except (ValueError,TypeError):candidates=[]
        if not missing:failure='NONE_PV_COMPLETE'
        elif candidates:failure='GRAPH_CANDIDATES_EXIST_BUT_FIELDS_EMPTY'
        elif any('DEVICE_MATCH:UNMATCHED_TRACE' in z for z in stages):failure='LEGEND_CATEGORY_MATCH_FAILED'
        elif any('TRACE:TRACES_DIGITIZED' in z for z in stages):failure='TRACES_DIGITIZED_BUT_NOT_ASSOCIATED'
        elif any('AXES:NO_CALIBRATED_AXES' in z for z in stages):failure='AXIS_CALIBRATION_FAILED'
        elif any('SELECT:JV_CONTEXT_FOUND' in z for z in stages):failure='FIGURE_SELECTED_BUT_NO_CANDIDATE'
        else:failure='NO_FIGURE_CANDIDATE_OR_AUDIT'
        results.append(dict(source_file=str(pdf),device_category=str(row.get('device_category') or ''),
            architecture=str(row.get('architecture') or ''),missing_pv_fields=';'.join(missing),
            stage_failure=failure,graph_candidates_attached=len(candidates),
            stability_trace_count=len(traces),unresolved_stability_protocols=';'.join(unresolved),
            audit_evidence=';'.join(sorted(stages))[:1400]))
    return results


def save(records,destination):
    with open(destination,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=COLS,extrasaction='ignore');w.writeheader();w.writerows(records)
