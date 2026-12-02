"""Evidence-preserving PV identity audit, independent of paper names/DOIs.

This code NEVER edits device_category, time series, ISOS assignments, fits,
or T80 values. It exposes cleaned matching aliases and reason codes only.
"""
from __future__ import annotations
import re, unicodedata

GRAPH_PREFIX=re.compile(r"^\s*(?:(?:[—–─―━\-]+|[•●○◯@eEoO])\s*){1,4}(?=[A-Za-z0-9])")
AXIS_UNITS=re.compile(r"(?i)(?:mA\s*[/·.]?\s*cm|A\s*[/·.]?\s*m|\bPCE\b|\bVoc\b|\bJsc\b|\bTime\b|\bVoltage\b|\bCurrent\b)")
SUSPICIOUS=re.compile(r"(?i)^(?:champion(?: cell| device)?|average|mean|median|time|voltage|current(?: density)?|normalized(?:\s+pce)?|\(?[Vv]\s*[_ ]?[Oo]?[Cc]\)?|[Jj]\s*\(?\s*mA\s*[/·.]?\s*cm.*\)?|pce\s*\(.*\)|ff\s*\(.*\))$")

def alias(label):
    raw=unicodedata.normalize('NFKC',str(label or '')).strip()
    # Marker swatches are observed formatting, not chemical identifiers.
    s=re.sub(r'^\s*[—–─―━\-]+\s*(?:[@eEoO•●○◯])?\s*[—–─―━\-]*\s*', '',raw)
    s=re.sub(r'^\s*[@•●○◯]\s*[—–─―━\-]*\s*','',s)
    return re.sub(r'\s+',' ',s).strip()

def classify(label):
    s=alias(label)
    if not s or SUSPICIOUS.fullmatch(s):return 'AXIS_OR_STATISTIC_NOT_DEVICE'
    if (('(' in s or ')' in s) and AXIS_UNITS.search(s) and len(s)<25):return 'AXIS_OR_STATISTIC_NOT_DEVICE'
    # Longer unparseable word salad, e.g. OCR gibberish, is review only.
    tokens=re.findall(r'[A-Za-z0-9]+',s)
    if len(tokens)>4 and not any(t.isdigit() for t in tokens) and not re.search(r'[+/@-]',s):
        return 'UNCONFIRMED_OCR_IDENTITY'
    return 'POTENTIAL_DEVICE'

def prepare(rows):
    changes=0
    for row in rows:
        name=str(row.get('device_category') or '')
        normalized=alias(name)
        status=classify(name)
        row['pv_matching_alias']=normalized if status=='POTENTIAL_DEVICE' else ''
        row['pv_identity_evidence_status']=status
        if normalized!=name:changes+=1
        # Preserve the actual stability label as-is, and do not fill false rows.
    return changes

def audit_missing(rows):
    fields=('pce0','voc0','jsc0','ff0')
    for r in rows:
        missing=[k for k in fields if r.get(k) in (None,'')]
        r['pv_missing_fields_audit']=','.join(missing)
        if r.get('pv_identity_evidence_status')!='POTENTIAL_DEVICE':
            r['pv_unfilled_reason']='UNRELIABLE_FIGURE_LEGEND_IDENTITY_REVIEW'
        elif not missing:r['pv_unfilled_reason']='COMPLETE_SOURCE_PV_SET'
        elif r.get('source_boxplot_median_candidates_json'):
            r['pv_unfilled_reason']='MEDIAN_EVIDENCE_AVAILABLE_DISTINCT_MEASUREMENT_POPULATION'
        elif r.get('final_pv_source_match_status'):
            r['pv_unfilled_reason']=r['final_pv_source_match_status']
        else:r['pv_unfilled_reason']='NO_UNAMBIGUOUS_MATCHED_SOURCE_MEASUREMENT'
