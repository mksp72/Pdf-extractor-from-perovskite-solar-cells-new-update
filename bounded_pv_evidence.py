"""Source-independent, bounded prose-to-JV extraction.

Operates on actual article text; rejects mixed, simulated, statistical and
certification contexts rather than treating every printed efficiency as a
single measured JV quartet.  Never contains a publication identifier.
"""
from __future__ import annotations
import re

METRICS = {'pce0':r'(?:PCE|power\s+conversion\s+efficienc(?:y|ies)|efficiency)',
           'voc0':r'(?:V\s*O\s*C|open[-\s]*circuit\s+voltage)',
           'jsc0':r'(?:J\s*S\s*C|short[-\s]*circuit\s+current(?:\s+density)?)',
           'ff0':r'(?:\bFF\b|fill\s+factor)'}
_VALUE = r'(\d{1,2}(?:\.\d{1,5})?)'
_GROUP = re.compile(r'(?:\b(?:PCE|power conversion efficiency|efficiency|V\s*O\s*C|J\s*S\s*C|FF|open[- ]circuit voltage|short[- ]circuit current|fill factor)\b)', re.I)


def _normalize(s):
    s=str(s).replace('\u00ad','').replace('\u2009',' ').replace('−','-').replace('–','-').replace('\u2212','-')
    s=re.sub(r'(?<=[a-zA-Z])-\s+(?=[a-z])','',s)
    return ' '.join(s.split())


def _values(t):
    """Find explicit metric-value pairs, permitting parenthetical labels and =."""
    found={}
    for key,name in METRICS.items():
        unit = '%' if key in ('pce0','ff0') else ('V' if key=='voc0' else r'mA')
        rx=re.compile(r'\b'+name+r'\b\s*(?:\(\s*(?:'+name+r')\s*[,)]\s*)?'
                      r'(?:\s*\)|\s*\(|\s*,|\s*of\b|\s*was\b|\s*at\b|\s*=|\s*:)*\s*'
                      +_VALUE+r'\s*'+unit+r'\b?' .replace('\\b?',''),re.I)
        # Percent units don't have word boundaries (a percent is punctuation).
        if key in ('ff0','pce0'):
            rx=re.compile(r'\b'+name+r'\b\s*(?:\(\s*(?:'+name+r')\s*[,)]\s*)?'
                          r'(?:\s*\)|\s*\(|\s*,|\s*of\b|\s*was\b|\s*at\b|\s*=|\s*:)*\s*'+_VALUE+r'\s*%',re.I)
        matches=[(m.start(),float(m.group(1))) for m in rx.finditer(t)]
        if len(matches)==1:found[key]=matches[0][1]
        if key=='ff0' and key not in found:
            m=re.search(r'\b(?:FF|fill factor)\b\s*(?:\([^)]{0,6}\))?\s*(?:of|=|:)?\s*(0\.\d{2,4})\b',t,re.I)
            if m:found[key]=100*float(m[1])
    return found


def _safe(values):
    if len(values)!=4:return False
    p,v,j,f=(values[k] for k in ('pce0','voc0','jsc0','ff0'))
    if not (2<p<40 and .5<v<2.8 and 2<j<42 and 25<f<99):return False
    return abs(v*j*f/100-p) <= max(.85,.055*p)


def _namekey(s):return re.sub(r'[^a-z0-9]+','',str(s).lower())

def _anchored_label(text, start, end, labels):
    # Identity requires explicit source-local mention, not nearest unrelated
    # citation or a short substring of a longer formula.
    left=text[max(0,start-350):start]
    # Never borrow a sample name from the preceding sentence merely because
    # it is close on the page (especially in control-versus-treated prose).
    sentence_breaks=list(re.finditer(r'\.\s+(?=[A-Z])',left))
    if sentence_breaks:left=left[sentence_breaks[-1].end():]
    right=text[end:min(len(text),end+100)]
    scored=[]
    for label in labels:
        l=str(label).strip()
        if not l or len(l)>85:continue
        # bare 'target' and 'control' can refer to any group: require nearby
        # sentence-specific phrase, not distant mention in an abstract.
        pat=re.compile(r'(?<![A-Za-z0-9])'+re.escape(l)+r'(?![A-Za-z0-9])',re.I)
        for mt in pat.finditer(left):
            dist=len(left)-mt.end()
            if dist>185:continue
            # Avoid matching a short label embedded in a longer compositional
            # expression, including 'SCN' inside PEA(SCN...).
            preceding=left[max(0,mt.start()-3):mt.start()]
            following=left[mt.end():mt.end()+3]
            if l.lower() in ('scn','pea','pic','pnic') and ('(' in preceding or '/' in preceding or ')' in following):continue
            scored.append((dist,-len(l),l))
        for mt in pat.finditer(right):
            if mt.start()<55:scored.append((185+mt.start(),-len(l),l))
    if not scored:return None
    scored.sort()
    if len(scored)>1 and scored[0][0]==scored[1][0] and scored[0][2]!=scored[1][2]:return None
    return scored[0][2]


def _four_metric_clusters(text, labels):
    """Recover exactly one measured quartet from a short source passage.

    Search around PCE anchors, but stop before a second PCE so printed champion
    and certified/MPP efficiencies cannot become one inferred measurement.
    """
    out=[]
    pce_rx=re.compile(r'\b'+METRICS['pce0']+r'\b\s*(?:of|=|:|was|at|reached)?\s*'+_VALUE+r'\s*%',re.I)
    for m in pce_rx.finditer(text):
        # Nearby PCE may describe a certification, simulation or module: these
        # are not comparable to small-cell champion JV measurements.
        before=text[max(0,m.start()-110):m.start()]
        if re.search(r'(?i)\b(?:certified|simulat(?:ed|ion)|calculated|theoretical|module|mean|average|median|steady[- ]state|stabilized|MPP|SPO)\b',before[-32:]):continue
        # Include metrics preceding the efficiency, while excluding previous
        # PCE blocks from the measurement window.
        left=max(0,m.start()-190);right=min(len(text),m.end()+185)
        previous=list(pce_rx.finditer(text,left,m.start()))
        if previous:left=max(left,previous[-1].end())
        following=pce_rx.search(text,m.end(),right)
        if following:right=min(right,following.start())
        # Exclude parameters belonging to the immediately preceding device
        # when the source explicitly starts a new sentence / group.
        boundary=[t.end() for t in re.finditer(r'\.\s+(?:For|In contrast|Compared with|Meanwhile|The|By contrast)\s+',text[left:m.start()],re.I)]
        if boundary:left+=boundary[-1]
        segment=text[left:right]
        values=_values(segment)
        # PCE in a 4-tuple is explicitly sourced from the anchored phrase.
        values['pce0']=float(m.group(1))
        if not _safe(values):continue
        label=_anchored_label(text,m.start(),m.end(),labels)
        # Prefer an exact name inside the short PCE clause over names in the
        # preceding context; a preceding sentence can name a different sample.
        direct=text[max(0,m.start()-38):m.end()+45]
        direct_hits=[l for l in labels if l and re.search(r'(?<![A-Za-z0-9])'+re.escape(l)+r'(?![A-Za-z0-9])',direct,re.I)]
        if direct_hits:label=max(direct_hits,key=len)
        out.append((label,values,segment[:330],m.start()))
    # Alternative grammar: "maximum PCE with X was 24.8%".
    alt=re.compile(r'\b(?:maximum|champion|best)?\s*(?:PCE|power conversion efficiency)\s+(?:of|with|for)\s+(.{2,65}?)\s+(?:was|is|reached|of)\s+(\d{1,2}(?:\.\d+)?)\s*%', re.I)
    for m in alt.finditer(text):
        left=max(0,m.start()-120);right=min(len(text),m.end()+190)
        nxt=pce_rx.search(text,m.end(),right)
        if nxt:right=nxt.start()
        seg=text[left:right]
        vals=_values(seg);vals['pce0']=float(m.group(2))
        if not _safe(vals):continue
        label=_anchored_label(text,m.start(),m.end(),labels)
        direct=text[m.start():m.end()]
        direct_hits=[l for l in labels if l and re.search(r'(?<![A-Za-z0-9])'+re.escape(l)+r'(?![A-Za-z0-9])',direct,re.I)]
        if direct_hits:label=max(direct_hits,key=len)
        if label and not any(existing[0]==label and existing[1]==vals for existing in out):
            out.append((label,vals,seg[:330],m.start()))
    return out


def _paired_from_to(text):
    """Find complete before/after quartets; DO NOT assign their sample labels."""
    pair={}
    for field,name in METRICS.items():
        unit='%' if field in ('pce0','ff0') else ('V' if field=='voc0' else 'mA')
        # A printed metric may have a second abbreviation, e.g.
        # "open-circuit voltage (Voc, from 1.14 V to 1.19 V)".
        rx=re.compile(r'\b'+name+r'\b(?:\s*\(\s*(?:V\s*O\s*C|J\s*S\s*C|FF|PCE)\s*,?)?'
                      r'\s*\(?\s*from\s*'+_VALUE+r'\s*'+unit+
                      r'(?:\s*cm\s*-?2)?\s*to\s*'+_VALUE+r'\s*'+unit,re.I)
        hits=list(rx.finditer(text))
        if len(hits)==1:pair[field]=(hits[0].start(),float(hits[0].group(1)),float(hits[0].group(2)))
    if len(pair)==4 and max(v[0] for v in pair.values())-min(v[0] for v in pair.values())<480:
        a={f:v[1] for f,v in pair.items()};b={f:v[2] for f,v in pair.items()}
        if _safe(a) and _safe(b):return a,b
    return None


def _area_near(text, start, end):
    local=text[max(0,start-145):min(len(text),end+130)]
    hits=list(re.finditer(r'(?i)\b(?:aperture|active|device)\s+area\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*cm\s*(?:2|\^2|−2)',local))
    return float(hits[-1].group(1)) if len(hits)==1 else None

def recover(rows, pages):
    """Yield source-attributed four-metric candidates. No PDF name rules."""
    labels={str(r.get('device_category') or '').strip() for r in rows}
    results=[]
    for filename,page,text in pages:
        normalized=_normalize(text)
        pair=_paired_from_to(normalized)
        if pair:
            for i,vals in enumerate(pair):
                results.append({'label':'', 'metrics':vals, 'source':f'{filename} p.{page}',
                                'kind':'bounded_before_after_unassigned', 'score':0, 'architecture':None,
                                'excerpt':normalized[:350], 'group':f'before_after_{i}', 'module':False, 'active_area_cm2':None})
        for label,vals,excerpt,pos in _four_metric_clusters(normalized,labels):
            results.append({'label':label or '','metrics':vals,'source':f'{filename} p.{page}',
                            'kind':('bounded_source_prose_jv' if label else 'bounded_source_prose_unassigned'), 'score':(9 if label else 0),'architecture':None,
                            'excerpt':excerpt,'group':None,'module':False, 'active_area_cm2':_area_near(normalized,pos,pos+65)})
    return results
