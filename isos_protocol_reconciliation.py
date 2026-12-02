"""Source-independent trace-level ISOS classification following Khenkin et al.

Does not modify measurements, fitted parameters, curves, or T80. The distinction
between source-reported protocols and inferred equivalent conditions is explicit.
Only source-local panel/caption evidence is used; never a DOI/device-name allowlist.
"""
from __future__ import annotations
import json, re
from pathlib import Path
from collections import defaultdict
import fitz

DARK = re.compile(r'(?i)\b(?:dark|shelf|stor(?:ed|age|ing)|glovebox|damp[ -]?heat|without\s+illumination)\b')
LIGHT = re.compile(r'(?i)\b(?:MPP|maximum\s+power\s+point|light[ -]soak\w*|light\s+stability|illumination|solar\s+simulat\w*|continuous\s+(?:operation|light)|one[ -]?sun|1[ -]?sun)\b')
INERT = re.compile(r'(?i)\b(?:nitrogen|argon|N\s*2\b|Ar\s+(?:atmosphere|glovebox)|inert(?:\s+(?:atmosphere|environment))?|glovebox)\b')
AMBIENT = re.compile(r'(?i)\b(?:RT|room[ -]?temperature|ambient[ -]?temperature)\b')
HUMID = re.compile(r'(?i)(?:85\s*%\s*(?:RH|relative\s+humidity)|(?:RH|relative\s+humidity)\s*[:=]?\s*85\s*%)')
TEMP = re.compile(r'(?i)(?<!\w)([-+]?\d{1,3}(?:\.\d+)?)\s*(?:°|º|o|degrees?\s*)?\s*C\b')
EXPLICIT = re.compile(r'(?i)\bISOS\s*[-–]?\s*(D|L|LC|O|T|V)\s*[-–]?\s*([123])\s*(I)?\b')
FIG = re.compile(r'(?im)^\s*(?:Fig\.?|Figure)\s*\d+\s*[|.:]')
PANEL = re.compile(r'(?i)(?<![\w])(?:\(([a-z])\)|(?<![\w])[a-z]\s+(?=[A-Z][a-z]))')
STABILITY_PHRASE = re.compile(r'(?i)\b(?:tracking|stability|stor(?:age|ed)|MPP|illumination|ageing|aging|retention|degradation)\b')

def _clean(text):
    return re.sub(r'\s+', ' ', str(text or '')).strip()

def _figure_caption(page_text):
    m=FIG.search(page_text)
    if not m:return ''
    # A figure caption may extend beyond one column. Search a bounded local span.
    return page_text[m.start():m.start()+3000]

def _split_caption(caption):
    """Extract panel-specific phrases from familiar (a), a, b, ... references.
    Uses only panel tokens at plausible boundaries, never sample names.
    """
    out={}
    for m in re.finditer(r'(?i)(?<!\w)(?:\(([a-z])\)|(?<=\s)([a-z]))\s+(?=[A-Z])',caption):
        letter=(m.group(1) or m.group(2)).lower()
        if letter not in out:out[letter]=[m.end(),None]
    keys=list(out)
    for i,k in enumerate(keys):
        end=out[keys[i+1]][0]-3 if i+1<len(keys) else len(caption)
        out[k]=caption[out[k][0]:end].strip()
    return out

def _explicit(text):
    found=EXPLICIT.findall(text)
    unique={f'ISOS-{a.upper()}-{b}{(c or "").upper()}' for a,b,c in found}
    return next(iter(unique)) if len(unique)==1 else None

def classify(evidence, prior=None):
    """Return protocol, basis, missing temperature metadata, and measurement mode.

    Evidence should be LOCAL to the stability panel, not a full page that may
    contain dark and light studies in one caption.
    """
    text=_clean(evidence)
    prior=str(prior or '')
    reported=_explicit(text)
    light=bool(LIGHT.search(text))
    dark=bool(DARK.search(text))
    # A glovebox is atmosphere evidence, not proof of dark storage.
    dark_direct=bool(re.search(r'(?i)\b(?:dark|shelf|storage|stored|storing|damp[ -]?heat|without\s+illumination)\b',text))
    if dark_direct and not re.search(r'(?i)\b(?:continuous\s+illumination|MPP\s+tracking)\b',text):kind='D'
    elif light:kind='L'
    elif dark_direct:kind='D'
    elif prior.startswith('ISOS-D') or prior=='DAMP_HEAT':kind='D'
    elif prior.startswith('ISOS-L'):kind='L'
    else:kind=None
    if reported:
        kind=reported.split('-')[1]
    temps=[float(x) for x in TEMP.findall(text)]
    ambient=bool(AMBIENT.search(text))
    temp=None
    if len({round(t,2) for t in temps})==1:temp=temps[0]
    elevated=(temp is not None and temp>=55)
    heavy_humidity=bool(HUMID.search(text))
    inert=bool(INERT.search(text))
    suffix='I' if inert else ''
    notes=[]
    if len({round(t,2) for t in temps})>1:notes.append('MULTIPLE_TEMPERATURES_LOCAL_CONTEXT')
    if reported:
        protocol=reported
        basis='EXPLICIT_IN_SOURCE'
    elif kind in ('D','L'):
        if heavy_humidity and elevated:level='3' if kind=='D' else '3'
        elif elevated:level='2'
        elif temp is None or ambient or (temp is not None and 15<=temp<=35):level='1'
        else:level='1'
        protocol=f'ISOS-{kind}-{level}{suffix}'
        basis=('CONDITION_INFERRED_TEMPERATURE_UNREPORTED' if temp is None and not ambient
               else 'CONDITION_INFERRED')
        if temp is None and not ambient:notes.append('TEMPERATURE_UNREPORTED_ASSUMED_AMBIENT')
        if temp is not None and elevated and temp not in (65,85):notes.append('NONSTANDARD_LEVEL_2_TEMPERATURE_REVIEW')
        if kind=='L' and not light:notes.append('LIGHT_INFERRED_FROM_PRIOR_TRACE_CLASSIFICATION')
        if kind=='D' and not dark_direct:notes.append('DARK_INFERRED_FROM_PRIOR_TRACE_CLASSIFICATION')
    else:
        protocol=prior or 'STABILITY_PROTOCOL_UNSPECIFIED'
        basis='INSUFFICIENT_SOURCE_EVIDENCE'
    mode=('STORAGE' if kind=='D' else 'MPP' if re.search(r'(?i)\bMPP\b|maximum\s+power\s+point',text)
          else 'ILLUMINATED_OPERATION' if kind=='L' else 'UNSPECIFIED')
    return {'protocol':protocol,'basis':basis,'temperature_c':temp,
            'atmosphere':'INERT' if inert else 'NOT_CONFIRMED_INERT',
            'mode':mode,'flags':notes,'evidence':text[:500]}

def reconcile(rows, main_pdf, supplemental_files=()):
    """Reclassify each present stability trace; never invent a missing trace."""
    paths={Path(p).name:Path(p) for p in (main_pdf,*supplemental_files)}
    page_cache={}
    def page_data(source,page):
        key=(source,int(page))
        if key in page_cache:return page_cache[key]
        p=paths.get(source)
        if p is None:
            # Local renamed/copied PDFs can carry a '(1)' filename suffix.
            normalized=lambda x:re.sub(r'\s*\(\d+\)(?=\.pdf$)','',str(x),flags=re.I).casefold()
            options=[v for k,v in paths.items() if normalized(k)==normalized(source)]
            if len(options)==1:p=options[0]
        if not p or not p.is_file():return ('',{})
        try:
            with fitz.open(p) as doc:
                t=doc[int(page)-1].get_text('text',sort=False)
            cap=_figure_caption(t)
            page_cache[key]=(cap,_split_caption(cap))
        except (OSError,IndexError,ValueError):page_cache[key]=('',{})
        return page_cache[key]
    # Identify charts of a shared figure that have no explicit subplot label.
    # Where the ordered caption contains exactly two stability panels and
    # there are exactly two chart indices, map them as a REVIEWABLE inference.
    group_charts=defaultdict(set)
    for row in rows:
        try:studies=json.loads(row.get('stability_data_json') or '[]')
        except (ValueError,TypeError):continue
        for s in studies:
            m=re.search(r'chart\s+(\d+)',str(s.get('figure','')),re.I)
            if m and not s.get('subplot_label'):
                group_charts[(s.get('pdf'),s.get('page'),str(row.get('architecture') or ''))].add(int(m.group(1)))
    changes=0
    for row in rows:
        try:studies=json.loads(row.get('stability_data_json') or '[]')
        except (ValueError,TypeError):continue
        if not isinstance(studies,list) or not studies:continue
        for study in studies:
            prior=study.get('protocol');source=study.get('pdf') or row.get('pdf_file');page=study.get('page')
            caption,panels=page_data(source,page) if page else ('',{})
            panel=study.get('subplot_label')
            if not panel:
                # Source readers sometimes store an explicit panel letter in
                # the figure string rather than `subplot_label`. This is
                # direct evidence, unlike guessing from chart numbering.
                _direct=re.search(r'(?i)\bfigure\s+panel\s+\(?([a-z])\)?\b',
                                  str(study.get('figure') or ''))
                if _direct and _direct.group(1).lower() in panels:
                    panel=_direct.group(1).lower()
            inferred_panel=False
            if not panel and caption:
                entries=[(p,t) for p,t in panels.items() if STABILITY_PHRASE.search(t) and
                         (re.search(r'(?i)\bMPP\b|tracking|continu(?:ous|ously)',t) or
                          re.search(r'(?i)\bdark\b|stored|storage|glovebox',t))]
                chart=re.search(r'chart\s+(\d+)',str(study.get('figure','')),re.I)
                charts=sorted(group_charts[(source,page,str(row.get('architecture') or ''))])
                if chart and len(entries)==2 and len(charts)==2 and int(chart.group(1)) in charts:
                    panel=entries[charts.index(int(chart.group(1)))][0]
                    inferred_panel=True
            phrase=panels.get(str(panel).lower(),'') if panel else ''
            # Panel evidence must dominate full caption, which often combines
            # dark-storage and illumination experimental descriptions.
            evidence=' '.join(x for x in (phrase,study.get('panel_caption') if not phrase else '') if x)
            if not evidence:
                # The original protocol type has more authority than a mixed
                # whole-figure caption; never mix the two test types.
                evidence=study.get('conditions') or ''
                if re.search(r'(?i)\b(?:dark|storage)\b',evidence) and re.search(r'(?i)\bMPP\b',evidence):
                    evidence=''
            # If panel phrase lacks temperature/environment, use only narrow
            # experimental source context, not unrelated page/Methods values.
            result=classify(evidence,prior)
            if inferred_panel:result['flags'].append('SUBPANEL_LINKED_BY_CHART_ORDER_REVIEW')
            if result['protocol']!=prior:changes+=1
            study['protocol_original']=prior
            study['protocol']=result['protocol']
            study['protocol_assignment_basis']=result['basis']
            study['protocol_temperature_c']=result['temperature_c']
            study['protocol_atmosphere']=result['atmosphere']
            study['protocol_evidence_excerpt']=result['evidence']
            study['protocol_review_flags']=result['flags']
            if result['mode']!='UNSPECIFIED':study['measurement_mode']=result['mode']
            elif str(result['protocol']).startswith('ISOS-D'):study['measurement_mode']='STORAGE'
        # Preserve exact curves, fits and all numeric measurements.
        row['stability_data_json']=json.dumps(studies,ensure_ascii=False)
        primary=str(row.get('primary_stability_figure') or '')
        preferred=next((s for s in studies if s.get('figure')==primary),studies[0])
        row['primary_stability_protocol']=preferred.get('protocol')
        row['primary_stability_protocol_basis']=preferred.get('protocol_assignment_basis')
        row['primary_stability_protocol_flags']=json.dumps(preferred.get('protocol_review_flags',[]))
        lights=[s for s in studies if bool(re.match(r'^ISOS-L-',str(s.get('protocol',''))))]
        darks=[s for s in studies if str(s.get('protocol','')).startswith('ISOS-D')]
        row['light_stability_protocol']=lights[0]['protocol'] if lights else None
        row['dark_stability_protocol']=darks[0]['protocol'] if darks else None
        row['light_stability_experiment_count']=len(lights)
        row['dark_stability_experiment_count']=len(darks)
        row['isos_reclassification_status']='TRACE_LEVEL_RECONCILED' if studies else 'NO_STUDIES'
    return changes
