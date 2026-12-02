"""Compare previous source-verified JV fields without overwriting new evidence.

Restores only blank values for an EXACT unambiguous publication, device category,
and architecture identity. Never overwrites a nonblank value. A prior value with
no defensible source marker is retained as an audit candidate, not promoted.
"""
from __future__ import annotations
from pathlib import Path
from openpyxl import load_workbook
import re, math
FIELDS=('pce0','voc0','jsc0','ff0')
def token(x):return re.sub(r'[^a-z0-9]+','',str(x or '').lower())
def finite(x):
    try:
        v=float(x);return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None


def _credible_origin(source):
    """Only specific evidence provenance can authorize restoring an older value.

    Generic assignment status (e.g. NO_CANONICAL_DEVICE_JV_MATCH) is NOT proof.
    Treat vague strings as review evidence instead of silently copying numbers.
    """
    s=str(source or '').strip().lower()
    if not s or any(t in s for t in ('missing','unresolved','no_canonical','not_found','unknown','ambiguous','failed')):
        return False
    return any(t in s for t in ('text','table','graph','curve','figure','prose','published','source','supplement','reverse','j-v','jv','previous_verified_baseline'))

def restore(rows, previous_xlsx):
    path=Path(previous_xlsx)
    if not path.is_file():raise FileNotFoundError(path)
    wb=load_workbook(path,read_only=True,data_only=True)
    try:
        ws=wb['ML_dataset']; it=ws.values;hdr=next(it)
        old=[dict(zip(hdr,r)) for r in it]
    finally:wb.close()
    index={}
    for r in old:
        k=(token(r.get('pdf_file')),token(r.get('device_category')),
           token(r.get('architecture')))
        index.setdefault(k,[]).append(r)
    recovered=[];conflicts=[]
    for row in rows:
        k=(token(row.get('pdf_file')),token(row.get('device_category')),
           token(row.get('architecture')))
        matches=index.get(k,[])
        if not matches:continue
        for field in FIELDS:
            vals={round(v,6) for r in matches if (v:=finite(r.get(field))) is not None}
            if len(vals)!=1:
                if len(vals)>1:conflicts.append(dict(pdf_file=row.get('pdf_file'),device_category=row.get('device_category'),field=field,reason='CONFLICTING_PREVIOUS_VALUES'))
                continue
            value=next(iter(vals))
            existing=finite(row.get(field))
            if existing is not None:
                if abs(existing-value)>max(.015*abs(existing),.03):
                    conflicts.append(dict(pdf_file=row.get('pdf_file'),device_category=row.get('device_category'),field=field,reason='CURRENT_AND_PREVIOUS_DISAGREE',current=existing,previous=value))
                continue
            origins=[str(r.get(field+'_source') or '') for r in matches if finite(r.get(field)) is not None]
            # Verified means source provenance, not a number from an unknown sheet.
            if not any(_credible_origin(x) for x in origins):
                conflicts.append(dict(pdf_file=row.get('pdf_file'),device_category=row.get('device_category'),field=field,reason='UNSOURCED_OLD_VALUE_REVIEW',previous=value))
                continue
            row[field]=value
            row[field+'_source']='PREVIOUS_VERIFIED_BASELINE: '+str(path.name)
            row['pv_regression_guard_status']='RESTORED_MISSING_VERIFIED_FIELD'
            recovered.append(dict(pdf_file=row.get('pdf_file'),device_category=row.get('device_category'),field=field,value=value))
    return recovered,conflicts
