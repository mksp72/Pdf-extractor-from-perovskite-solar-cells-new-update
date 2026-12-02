"""Conservative, publication-local colour fallback for stability / J-V evidence.

Uses no source-specific title, DOI, formulation names or expected numerical
parameters. All measurement candidates are sourced from the already written
PHYSICS audit produced by the graph digitizer. Never matches a colour across
publications and never infers an unobserved colour from a category name.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

FIELDS = ('pce0', 'voc0', 'jsc0', 'ff0')
COLORS = {'blue','cyan','red','orange','green','violet','purple','magenta','yellow'}
ALIASES = {'purple':'violet'}


def normalize_color(value):
    value = str(value or '').casefold().strip()
    return ALIASES.get(value, value) if value in COLORS else None


def _n(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError,TypeError):
        return None


def quartet(metrics):
    p,v,j,f = (_n(metrics.get(k)) for k in FIELDS)
    return (None not in (p,v,j,f) and 0 < p <= 55 and .35 < v < 5
            and 1 < j < 65 and 15 < f <= 100
            and abs(v*j*f/100-p) <= max(.9,.06*p))


def row_colors(row):
    observed=set()
    direct=normalize_color(row.get('stability_legend_color'))
    if direct:observed.add(direct)
    for key in ('stability_data_json','stability_experiments_json','stability_studies_json'):
        try: series=json.loads(row.get(key) or '[]')
        except (ValueError,TypeError):continue
        if isinstance(series,dict):series=list(series.values())
        if not isinstance(series,list):continue
        for part in series:
            if not isinstance(part,dict):continue
            c=normalize_color(part.get('source_device_color') or part.get('stability_legend_color'))
            if c:observed.add(c)
    return observed


def _candidate_key(record):
    return (str(record.get('source_file') or '').strip(),
            str(record.get('source_page') or '').strip(),
            str(record.get('panel') or '').strip(),normalize_color(record.get('color')))


def _candidates(audit_csv):
    path=Path(audit_csv)
    if not path.is_file():return []
    result=[]
    with path.open('r',encoding='utf-8-sig',newline='') as handle:
        for entry in csv.DictReader(handle):
            if entry.get('stage')!='PHYSICS' or entry.get('status')!='CURVE_MEASURED_UNASSIGNED':continue
            color=normalize_color(entry.get('color'))
            if color is None:continue
            metrics={k:_n(entry.get(k)) for k in FIELDS}
            if not quartet(metrics):continue
            result.append({**entry,'color':color,'metrics':metrics,'key':_candidate_key(entry)})
    return result


def reconcile(rows,audit_csv,publication_files=()):
    """Populate only uniquely paired, physical, publication-local color traces.

    This is deliberately strict: every row must have exactly one observed
    stability color; a color must occur for exactly one stability identity;
    color must appear in only one unique J-V panel/measurement and the source
    must belong to this paper or its explicitly paired supplement.
    Existing measurements and conflicting figure-legend labels are vetoes.
    """
    allowed={Path(str(p)).name.casefold() for p in publication_files if p}
    candidates=_candidates(audit_csv)
    by_color=defaultdict(list)
    for c in candidates:
        if allowed and Path(c['source_file']).name.casefold() not in allowed:continue
        by_color[c['color']].append(c)
    holders=defaultdict(list)
    for i,r in enumerate(rows):
        colors=row_colors(r)
        r['color_jv_fallback_status']='NO_STABILITY_TRACE_COLOR' if not colors else 'COLOR_MATCH_NOT_RESOLVED'
        if len(colors)==1:
            holders[next(iter(colors))].append(i)
        elif len(colors)>1:
            r['color_jv_fallback_status']='CONFLICTING_STABILITY_TRACE_COLORS'
    filled=0; linked=0; rejected=0
    for color,indices in holders.items():
        pool=by_color.get(color,[])
        if len(indices)!=1:
            for i in indices:rows[i]['color_jv_fallback_status']='SHARED_STABILITY_COLOR_AMBIGUOUS'
            rejected+=len(indices);continue
        i=indices[0];row=rows[i]
        if not pool:
            row['color_jv_fallback_status']='NO_SAME_COLOR_MEASURED_JV'
            continue
        # A trace color repeated on separate panels can refer to unrelated
        # devices. Accept only one source panel and one complete quartet.
        keys={c['key'] for c in pool}
        if len(keys)!=1:
            row['color_jv_fallback_status']='MULTIPLE_JV_PANELS_SAME_COLOR'
            rejected+=1;continue
        candidate=pool[0];values=candidate['metrics']
        # Never replace/complete a partial row from a potentially different
        # illumination, area, scan, or device population.
        populated={k:_n(row.get(k)) for k in FIELDS}
        if any(v is not None for v in populated.values()):
            row['color_jv_fallback_status']='EXISTING_VALUES_NOT_OVERRIDDEN'
            continue
        # If the graph reader already attached this colour to a *different*
        # label on the very same panel, do not override the local legend.
        conflict=False
        with Path(audit_csv).open('r',encoding='utf-8-sig',newline='') as f:
            for d in csv.DictReader(f):
                if (d.get('stage')=='DEVICE_MATCH' and d.get('status')=='CANDIDATE_ATTACHED'
                    and _candidate_key(d)==candidate['key']
                    and d.get('device_category')
                    and str(d['device_category']).strip().casefold()!=str(row.get('device_category') or '').strip().casefold()):
                    conflict=True;break
        if conflict:
            row['color_jv_fallback_status']='LOCAL_JV_LEGEND_CONFLICT'
            rejected+=1;continue
        for k in FIELDS:
            row[k]=round(values[k],5)
            row[k+'_source']=('GRAPH_COLOR_FALLBACK_REVIEW:'+candidate['source_file']+
                               ':page='+str(candidate['source_page'])+
                               ':panel='+str(candidate['panel'])+':color='+color)
            filled+=1
        row['color_jv_fallback_status']='COLOR_ONLY_UNIQUE_MATCH_REVIEW'
        row['color_jv_evidence_file']=candidate['source_file']
        row['color_jv_evidence_page']=candidate['source_page']
        row['color_jv_evidence_panel']=candidate['panel']
        row['color_jv_evidence_color']=color
        row['color_jv_confidence']='PROVISIONAL_COLOR_ONLY'
        linked+=1
    return {'filled_cells':filled,'linked_rows':linked,'rejected_ambiguous':rejected,
            'measured_graph_traces':len(candidates)}
