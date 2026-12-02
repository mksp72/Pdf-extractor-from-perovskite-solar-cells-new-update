"""Audit the ACTUAL exported Excel workbook, not the source candidate counters.

Publication-level comparison counts rows, experiments, and unresolved PV fields.
Never modifies extraction results or assigns a missing parameter by guessing.
"""
from __future__ import annotations
import json, csv, math
from collections import defaultdict
from pathlib import Path
from openpyxl import load_workbook

def _records(book,sheet):
    if sheet not in book:return []
    it=iter(book[sheet].values)
    header=next(it,None)
    if not header:return []
    return [dict(zip(header,row)) for row in it if any(x is not None for x in row)]

def run(path, log_path=None):
    path=Path(path)
    book=load_workbook(path,data_only=True,read_only=True)
    try:
        devices=_records(book,'ML_dataset')
        experiments=_records(book,'Stability_experiments')
        unverified=_records(book,'Unverified_device_labels')
    finally:book.close()
    paper=defaultdict(lambda:dict(device_rows=0,experiment_records=0,quarantined_records=0,
                jv_complete=0,jv_incomplete=0,jv_empty=0,missing_cells=0,unresolved_protocol=0))
    for d in devices:
        obj=paper[str(d.get('pdf_file') or '')];obj['device_rows']+=1
        vals=[d.get(k) for k in ('pce0','voc0','jsc0','ff0')]
        missing=sum(v is None or v=='' for v in vals)
        obj['missing_cells']+=missing
        obj['jv_complete' if missing==0 else 'jv_empty' if missing==4 else 'jv_incomplete']+=1
    for e in experiments:
        obj=paper[str(e.get('pdf_file') or '')];obj['experiment_records']+=1
        if 'UNRESOLVED' in str(e.get('protocol') or ''):obj['unresolved_protocol']+=1
    for r in unverified:
        paper[str(r.get('source_pdf') or r.get('pdf_file') or '')]['quarantined_records']+=1
    records=[dict(pdf_file=name,**item) for name,item in sorted(paper.items())]
    out=path.with_name(path.stem+'_publication_acceptance.csv')
    with out.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['pdf_file','device_rows','experiment_records','quarantined_records',
                                     'jv_complete','jv_incomplete','jv_empty','missing_cells','unresolved_protocol'])
        w.writeheader();w.writerows(records)
    summary={'device_rows':len(devices),'experiment_records':len(experiments),
             'unverified_labels':len(unverified),
             'complete_jv_rows':sum(i['jv_complete'] for i in paper.values()),
             'missing_jv_cells':sum(i['missing_cells'] for i in paper.values()),
             'unresolved_experiment_protocols':sum(i['unresolved_protocol'] for i in paper.values()),
             'coverage_file':str(out)}
    js=path.with_name(path.stem+'_acceptance.json')
    js.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary
