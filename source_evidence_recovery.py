"""Publication-agnostic late PV evidence extraction. Never touches stability arrays.

Only evidence appearing in the supplied files can be used. Supported:
- Named reverse/forward JV table records in PDF reading order;
- paired, source-labelled control-vs-treated reverse PCE comparison clauses;
- named initial PCE values for an aging plot kept DISTINCT from JV PCE;
- a unique, explicitly stated optical band gap attributed by shared absorber.

No names, DOI, title, figure numbers, or measurement values from test articles are stored here.
"""
from __future__ import annotations
import re
from pathlib import Path
from collections import defaultdict
import fitz
from pv_identity_last_pass import alias, classify

FIELD_NAMES=('pce0','voc0','jsc0','ff0')
NUM=r'(\d{1,3}(?:\.\d+)?)'
PERCENT=r'(\d{1,3}(?:\.\d+)?)\s*(?:%|percent)'

def _norm(s):
    s=str(s or '').casefold().replace('₂','2').replace('₃','3').replace('⁻','-')
    return re.sub(r'[^a-z0-9]+','',s)

def _pdf_pages(main,supplements=()):
    for x in (main,*supplements):
        p=Path(x)
        if not p.exists() or p.suffix.lower()!='.pdf':continue
        try:
            with fitz.open(p) as doc:
                for i,page in enumerate(doc,1):
                    yield p.name,i,page.get_text('text',sort=False)
        except (OSError,ValueError):continue

def _labels(rows):
    mapping=defaultdict(list)
    for row in rows:
        if classify(row.get('device_category'))!='POTENTIAL_DEVICE':continue
        for label in (row.get('pv_matching_alias'),row.get('device_category'),row.get('device_category_canonical')):
            key=_norm(alias(label))
            if len(key)>=2 and row not in mapping[key]:mapping[key].append(row)
    return mapping

def _candidate_from_table(page):
    """Read scan direction followed by Jsc, Voc, FF, PCE; support row-wise text
    and the PDF layout where each value occupies its own line. Header check is
    essential to avoid interpreting other tabulations as photovoltaic data.
    """
    headers=' '.join(page.split())
    if not (re.search(r'\bJ\s*sc\b',headers,re.I) and
            re.search(r'\bV\s*oc\b',headers,re.I) and
            re.search(r'\bFF\b',headers,re.I) and
            re.search(r'\bPCE\b',headers,re.I)):return []
    lines=[x.strip() for x in page.splitlines() if x.strip()]
    results=[]
    for i,token in enumerate(lines):
        if not re.fullmatch(r'(?i)(reverse|backward|forward|forwards|rev|fwd|rs|fs)',token):continue
        # A row may be split across lines, or embedded in a single text line.
        # Consume values only until a new label, section or scan is encountered.
        tail=' '.join(lines[i+1:i+6])
        m=re.match(r'^\s*'+r'\s+'.join([NUM]*4)+r'\b',tail)
        if not m:continue
        j,v,ff,pce=[float(z) for z in m.groups()]
        if not (0<j<75 and 0.3<v<2.1 and 5<ff<=100 and 0<pce<45):continue
        if abs(v*j*ff/100-pce)>max(.85,pce*.065):continue
        # Device label usually precedes the reverse and forward pair. Find the
        # nearest nonnumeric line, excluding standard table headings/units.
        label=None
        for prev in lines[max(0,i-5):i][::-1]:
            if re.fullmatch(r'(?i)(SAM|Device|Direction|Reverse|Forward|RS|FS|HI|PCE.*|FF.*|Voc.*|Jsc.*|\[.*\]|\d+(?:\.\d+)?)',prev):continue
            if len(prev)>48 or not re.search(r'[A-Za-z]',prev):continue
            label=prev;break
        if label:
            direction='reverse' if token.lower() in ('reverse','backward','rev','rs') else 'forward'
            results.append(dict(label=label, direction=direction, data=dict(pce0=pce,voc0=v,jsc0=j,ff0=ff)))
    return results

def _find_reverse_comparison(text,rows):
    """Handle statements 'PCE from A% (reverse)/B% (forward) to
    C% (reverse)/D% (forward)' only if local context explicitly defines
    a control/reference and a modified/target pair.
    """
    clean=' '.join(text.replace('−','-').replace('–','-').split())
    rx=re.compile(r'(?i)\b(?:PCE|efficiency)\s+from\s*'+PERCENT+
         r'\s*\(\s*(?:reverse|backward|rev)\s*\)\s*/\s*'+PERCENT+
         r'\s*\(\s*(?:forward|forwards|fwd)\s*\)\s+to\s*'+PERCENT+
         r'\s*\(\s*(?:reverse|backward|rev)\s*\)\s*/\s*'+PERCENT+
         r'\s*\(\s*(?:forward|forwards|fwd)\s*\)')
    out=[]
    for m in rx.finditer(clean):
        context=clean[max(0,m.start()-400):m.start()]
        if not re.search(r'(?i)\b(?:control|pristine|reference|untreated)\b',context):continue
        if not re.search(r'(?i)\b(?:target|treated|modified|passivated)\b',context):continue
        controls=[r for r in rows if _norm(alias(r.get('device_category'))) in ('control','reference','pristine','untreated')]
        treated=[r for r in rows if _norm(alias(r.get('device_category'))) in ('target','treated','modified')]
        if len(controls)!=1 or len(treated)!=1:continue
        values=list(map(float,m.groups()))
        out.extend([(controls[0],values[0],values[1]),(treated[0],values[2],values[3])])
    return out

def _initial_stability_pce(text,rows):
    """Parse aligned names/percentages from 'initial PCE of A, B and C
    devices is x%, y% and z%'. This is an aging baseline, NOT a JV metric.
    """
    t=' '.join(text.split())
    rx=re.compile(r'(?i)\binitial\s+PCE\s+of\s+(.{3,105}?)\s+devices?\s+(?:is|are|was|were)\s+(.{3,120}?)(?:,\s*respectively\b|(?<=%)\.(?=\s+[A-Z])|;)')
    out=[]
    for m in rx.finditer(t):
        if '±' in m.group(2) or '+/-' in m.group(2):
            continue  # uncertainty terms need their own parser, not raw percentage matching
        names=re.split(r'\s*(?:,|\band\b)\s*',m.group(1))
        names=[re.sub(r'(?i)\b(?:the|devices?)\b','',x).strip() for x in names]
        vals=[float(x) for x in re.findall(PERCENT,m.group(2))]
        if len(names)!=len(vals) or len(vals)<2:continue
        for label,value in zip(names,vals):
            matches=[r for r in rows if _norm(alias(r.get('device_category')))==_norm(label)]
            if len(matches)==1:out.append((matches[0],value))
    return out

def _set_if_missing(row,key,value,source,method):
    if row.get(key) not in (None,''):return False
    row[key]=round(value,5)
    row[key+'_source']=source
    row['source_pv_evidence_method']=method
    return True

def recover(rows,main_pdf,supplements=()):
    if not rows:return {'jv_fields':0,'reverse_pce_fields':0,'initial_stability_pce':0}
    labels=_labels(rows)
    stats=defaultdict(int)
    # Per-publication evidence is scanned in source order. Never use filename
    # as a matcher; filename is only recorded as provenance.
    reverse_pairs=defaultdict(dict)
    for filename,page,text in _pdf_pages(main_pdf,supplements):
        src=f'{filename} p.{page}'
        for c in _candidate_from_table(text):
            matched=labels.get(_norm(c['label']),[])
            if len(matched)!=1:continue
            row=matched[0]
            reverse_pairs[id(row)][c['direction']]=(c['data'],src,row)
        for row,rev,fwd in _find_reverse_comparison(text,rows):
            if row.get('pce0') not in (None,'') and str(row.get('jv_selected_scan_direction') or '').lower()=='forward':
                row['source_previous_lower_priority_jv_values']=str({k:row.get(k) for k in FIELD_NAMES})
                for k in FIELD_NAMES: row[k]=None
            if _set_if_missing(row,'pce0',rev,src,'EXPLICIT_REVERSE_PCE_COMPARISON'):
                stats['reverse_pce_fields']+=1
                row['jv_selected_scan_direction']='reverse'
            row['source_forward_pce_pct']=fwd
            row['source_hi_signed_pct']=round(100*(rev-fwd)/rev,5) if rev else None
        for row,pce in _initial_stability_pce(text,rows):
            if _set_if_missing(row,'reported_stability_initial_pce_pct',pce,src,'STABILITY_BASELINE_NOT_JV'):
                stats['initial_stability_pce']+=1
    for v in reverse_pairs.values():
        if 'reverse' not in v:continue
        data,src,row=v['reverse']
        # Do not overwrite earlier evidence; conflicting populations must be
        # explicit rather than changed without provenance.
        existing={k:row.get(k) for k in FIELD_NAMES if row.get(k) not in (None,'')}
        direction=str(row.get('jv_selected_scan_direction') or '').lower()
        evidence=str(row.get('pce0_source') or row.get('jv_selected_measurement_source') or '').lower()
        replace_lower_priority=(direction in ('forward','forwards') or 'boxplot' in evidence or 'box_plot' in evidence)
        if existing and not replace_lower_priority and any(abs(float(data[k])-float(x))>{'pce0':.20,'voc0':.025,'jsc0':.4,'ff0':1.}[k] for k,x in existing.items()):
            row['source_reverse_jv_conflict']='EXISTING_VALUES_DIFFER_FROM_SOURCE_REVERSE_SCAN'
            row['source_reverse_jv_evidence']=str(data)
            continue
        if replace_lower_priority and existing:
            row['source_previous_lower_priority_jv_values']=str(existing)
            for k in FIELD_NAMES:
                row[k]=None  # one coherent reverse set replaces forward/boxplot evidence
        for k,value in data.items():
            if _set_if_missing(row,k,value,src,'REVERSE_SCAN_COMPLETE_TABLE'):stats['jv_fields']+=1
        if 'forward' in v:
            fw=v['forward'][0]
            if fw['pce0'] and data['pce0']:
                row['source_hi_signed_pct']=round(100*(data['pce0']-fw['pce0'])/data['pce0'],5)
                row['source_forward_pce_pct']=fw['pce0']
                row['source_reverse_pce_pct']=data['pce0']
        row['jv_selected_scan_direction']='reverse'
    return dict(stats)
