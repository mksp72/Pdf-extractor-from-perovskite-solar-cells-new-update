"""Merge complementary stability-device evidence from independent source readers.

Publication agnostic: no known identifiers, labels, figure numbers, or stored data.
Do not equate a material formulation and a scan/replicate with an additional device.
Preserve initial reader rows when both readers find the same device; keep the
secondary reader's distinct source evidence in a diagnostic field only.
"""
from __future__ import annotations
import json
import re
import unicodedata

_NON_DEVICE = re.compile(
    r"^(?:champion(?:\s+(?:cell|device))?|average|mean|median|" 
    r"(?:v\s*[_ ]?oc|j\s*[_ ]?sc|ff|pce|eqe|s\s*p\s*o)(?:\s*\([^)]*\))?|"
    r"time(?:\s*\([^)]*\))?|current(?:\s+density)?(?:\s*\([^)]*\))?|"
    r"voltage(?:\s*\([^)]*\))?|normalized\s+pce|"
    r"reverse|forward|initial|aged|with|without)$", re.I)


def canonical(label):
    value=unicodedata.normalize('NFKC',str(label or ''))
    value=re.sub(r'\s+',' ',value).strip()
    try:
        from hysteresis_recovery import canonical_scan_label
        value=canonical_scan_label(value)[0].strip()
    except ImportError:
        pass
    return re.sub(r'[^a-z0-9]+','',value.casefold())


def is_non_device_label(label):
    value=str(label or "").strip()
    # Reject axis labels even when OCR introduces curly apostrophes,
    # superscripts, broken unit brackets, or unmatched parentheses.
    axis_clean=unicodedata.normalize('NFKC',value).casefold()
    if re.match(r'^\s*(?:j|jsc|current(?:\s+density)?|v|voltage|pce|ff|eqe)\s*[\(\[\{]',axis_clean):
        return True
    if re.fullmatch(r'(?i)\s*(?:ma|mv|cm|a)\s*[/\^0-9\-–²³\s]+',axis_clean):
        return True
    return not value or bool(_NON_DEVICE.fullmatch(value))


def credible(row):
    name=str(row.get('device_category') or '').strip()
    if is_non_device_label(name):return False
    if name.lower().startswith(('unassigned_', 'unknown_', 'series_')):return False
    try:
        studies=json.loads(row.get('stability_data_json') or '[]')
    except (ValueError,TypeError):return False
    if not isinstance(studies,list) or not studies:return False
    for study in studies:
        xs=study.get('time_h') or []
        ys=study.get('retention_pct') or []
        if len(xs)>=8 and len(xs)==len(ys):return True
    return False


def merge(rows,secondary_rows):
    """Keep distinct confirmed formulations, without silently replacing the first reader.

    Returns `(merged_rows, audit)`; audit explains exclusions. All added traces
    remain explicitly non-training-ready until independently validated.
    """
    merged=list(rows)
    existing={}
    for r in merged:
        existing.setdefault(canonical(r.get('device_category')),[]).append(r)
    audit=[]
    for candidate in secondary_rows:
        name=str(candidate.get('device_category') or '')
        key=canonical(name)
        if not credible(candidate):
            audit.append({'device_category':name,'decision':'REJECT_NON_DEVICE_OR_UNSUPPORTED_TRACE'})
            continue
        if key in existing:
            matches=existing[key]
            # Identical labels can represent different architectures. Never
            # merge across a known architecture disagreement.
            carch=str(candidate.get('architecture') or '').strip().lower()
            compatible=[r for r in matches if not carch or not str(r.get('architecture') or '').strip()
                        or str(r.get('architecture')).strip().lower()==carch]
            if len(compatible)!=1:
                audit.append({'device_category':name,'decision':'IDENTITY_AMBIGUOUS_TRACE_RETAIN_FOR_REVIEW',
                              'pending_secondary_row_json':json.dumps(candidate,ensure_ascii=False,default=str)})
                continue
            dst=compatible[0]
            try: old=json.loads(dst.get('stability_data_json') or '[]')
            except (TypeError,ValueError): old=[]
            try: fresh=json.loads(candidate.get('stability_data_json') or '[]')
            except (TypeError,ValueError): fresh=[]
            if not isinstance(old,list):old=[]
            if not isinstance(fresh,list):fresh=[]
            def fingerprint(t):
                return (str(t.get('pdf') or ''),str(t.get('page') or ''),
                        str(t.get('figure') or ''),str(t.get('protocol') or ''),
                        tuple(round(float(v),2) for v in (t.get('time_h') or [])[:30]),
                        tuple(round(float(v),2) for v in (t.get('retention_pct') or [])[:30]))
            known={fingerprint(t) for t in old if isinstance(t,dict)}
            added=0
            for trace in fresh:
                if not isinstance(trace,dict):continue
                fp=fingerprint(trace)
                if fp in known:continue
                trace=dict(trace)
                trace.setdefault('secondary_reader_provenance',candidate.get('extraction_method'))
                trace.setdefault('secondary_reader_review_status','MERGED_DISTINCT_MEASUREMENT_PENDING_VISUAL_QC')
                old.append(trace);known.add(fp);added+=1
            if added:
                dst['stability_data_json']=json.dumps(old,ensure_ascii=False)
                dst['stability_experiment_count']=len(old)
            audit.append({'device_category':name,'decision':'EXISTING_CATEGORY_TRACES_MERGED',
                          'added_distinct_experiments':added})
            continue
        c=dict(candidate)
        c['ml_training_ready']=False
        c['category_discovery_status']='COMPLEMENTARY_READER_PENDING_VISUAL_QC'
        c['category_legend_source']=str(c.get('category_legend_source') or 'SECONDARY_PLOT_LEGEND')
        merged.append(c);existing.setdefault(key,[]).append(c)
        audit.append({'device_category':name,'decision':'ADDED_MISSING_SOURCE_DEVICE'})
    return merged,audit
