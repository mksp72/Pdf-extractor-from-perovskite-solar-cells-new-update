"""FAST: project an already-extracted XLSX to one row per device formulation.

No figure OCR, stability curve digitization, fitting, or PDF batch processing.
Example:
  python restructure_existing_workbook.py --input existing.xlsx --output device_centric.xlsx --pdf-dir papers
"""
from __future__ import annotations
import argparse
from pathlib import Path
from openpyxl import load_workbook
from perovskite_onefile_final import write_excel


def _records(ws):
    iterator=ws.iter_rows(values_only=True)
    header=next(iterator,None)
    if not header:return []
    cols=[str(x) if x is not None else '' for x in header]
    return [dict(zip(cols,row)) for row in iterator if any(x is not None for x in row)]


def run(input_xlsx,output_xlsx,pdf_dir=None):
    source=Path(input_xlsx)
    destination=Path(output_xlsx)
    if source.resolve()==destination.resolve():
        raise ValueError('Output must be different from the source: preserve original dataset.')
    wb=load_workbook(source,read_only=True,data_only=True)
    try:
        if 'ML_dataset' not in wb:
            raise ValueError('Input workbook must have an ML_dataset sheet')
        rows=_records(wb['ML_dataset'])
        inv=_records(wb['Stability_protocol_inventory']) if 'Stability_protocol_inventory' in wb else []
    finally:wb.close()
    paths={}
    if pdf_dir:
        for p in Path(pdf_dir).rglob('*.pdf'):
            paths[p.name]=p
    count=write_excel(rows,destination,protocol_inventory=inv,pdf_paths=paths)
    print(f'RESTRUCTURED {len(rows)} original records -> {count} device records: {destination}')
    print('Original Excel remains unchanged. Unverified OCR identities are in Unverified_device_labels.')
    return count

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--pdf-dir',help='Optional folder of source PDFs for OCR-category evidence checking (does not run digitization)')
    args=ap.parse_args()
    run(args.input,args.output,args.pdf_dir)
