"""Targeted real-PDF J-V reprocessing without repeating stability digitization.

Input should be the pre-consolidation workbook (retains all source curves).
The output is ALWAYS a new file; the input and the original PDFs are untouched.
Use --previous-xlsx for defensible older source-backed numbers.
"""
from __future__ import annotations
import argparse, json, re, csv
from pathlib import Path
from repair_existing_workbook import load_rows
from perovskite_onefile_final import write_excel
from pv_regression_guard import restore
from source_jv_panel_recovery import recover as graphical_recover
from context_device_evidence_linker import recover as contextual_recover
from export_acceptance_audit import run as acceptance

def norm(name):
    s=Path(str(name)).name.lower()
    s=re.sub(r'\s*\(\d+\)(?=\.pdf$)','',s)
    return re.sub(r'[^a-z0-9]','',s)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--pdf-dir',required=True)
    ap.add_argument('--previous-xlsx',default=None)
    ap.add_argument('--only',action='append',default=[],help='Optional substring of PDF filename; may repeat')
    a=ap.parse_args()
    if Path(a.input).resolve()==Path(a.output).resolve():
        ap.error('Output must be a different file; never overwrite raw measurements')
    rows,inv=load_rows(a.input)
    original_experiments=sum(len(json.loads(r.get('stability_data_json') or '[]')) for r in rows)
    pdfs=sorted(Path(a.pdf_dir).glob('*.pdf'))
    selected=[x for x in pdfs if not a.only or any(key.lower() in x.name.lower() for key in a.only)]
    records=[];matched=set()
    for source in selected:
        subset=[r for r in rows if norm(r.get('pdf_file'))==norm(source.name)]
        if not subset:
            records.append({'pdf':source.name,'status':'NO_EXACT_SOURCE_IDENTITY','device_rows':0})
            continue
        if norm(source.name) in matched:
            records.append({'pdf':source.name,'status':'DUPLICATE_SOURCE_FILENAME_SKIPPED','device_rows':len(subset)})
            continue
        matched.add(norm(source.name))
        try:
            result=graphical_recover(subset,source,[],audit_path=Path(a.output).parent/(source.stem+'_jv_stages.csv'))
            context=contextual_recover(subset,source,[])
            records.append({'pdf':source.name,'status':'PROCESSED','device_rows':len(subset),
                           'graph_traces':result.get('traces'),
                           'graph_attached':result.get('assigned_candidates'),
                           'cells_promoted':context.get('filled_cells'),
                           'page_errors':result.get('page_errors')})
        except Exception as e:
            records.append({'pdf':source.name,'status':'EXCEPTION','device_rows':len(subset),
                           'error':type(e).__name__+':'+str(e)[:300]})
    restored=[];conflicts=[]
    if a.previous_xlsx:
        restored,conflicts=restore(rows,a.previous_xlsx)
    paths={r.get('pdf_file'):p for p in selected for r in rows if norm(r.get('pdf_file'))==norm(p.name)}
    write_excel(rows,a.output,protocol_inventory=inv,pdf_paths=paths)
    summary=acceptance(a.output)
    summary['input_experiment_count']=original_experiments
    summary['prior_values_restored']=len(restored)
    summary['prior_value_conflicts']=len(conflicts)
    summary['processed_sources']=records
    out=Path(a.output).with_name(Path(a.output).stem+'_reprocess_log.json')
    out.write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
    print(json.dumps(summary,indent=2,default=str))

if __name__=='__main__':main()
