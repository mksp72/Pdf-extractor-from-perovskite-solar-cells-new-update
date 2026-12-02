"""Evidence-first J-V assignments to already discovered stability device labels.

No publication IDs, figure numbers, chemistry keywords or numerical defaults.
Always retain the original scanned text and the source page. Never mix cells,
scan directions, device sizes, or PCE from a stabilized MPP experiment.
"""
from __future__ import annotations
import re, math
from pathlib import Path
import fitz
from hysteresis_recovery import canonical_scan_label, canonical_key

PCE=re.compile(r'(?i)\b(?:PCE|power conversion efficiency|efficiency)\s*(?:of|:|=|was|reaches|at)?\s*(?:approximately|~|≈)?\s*(\d{1,2}(?:\.\d{1,3})?)\s*%')
VOC=re.compile(r'(?i)\bV\s*[_ ]?\s*OC\s*(?:of|:|=|was)?\s*(\d+(?:\.\d+)?)\s*V')
JSC=re.compile(r'(?i)\bJ\s*[_ ]?\s*SC\s*(?:of|:|=|was)?\s*(\d+(?:\.\d+)?)')
FF=re.compile(r'(?i)\b(?:FF|fill\s+factor)\s*(?:of|:|=|was)?\s*(\d+(?:\.\d+)?)\s*%?')

def _clean(s):
    return re.sub(r'\s+',' ',s).replace('\u00ad','').strip()

def _valid(p,v,j,f):
    if f<=1:f*=100
    if not (2<p<=45 and .3<v<2.8 and 2<j<48 and 30<f<=100):return None
    expected=v*j*f/100
    if abs(expected-p)>max(.6,.045*p):return None
    return dict(pce0=float(p),voc0=float(v),jsc0=float(j),ff0=float(f))

def _extract_prose(pdf):
    out=[]
    with fitz.open(pdf) as d:
        for pi,page in enumerate(d):
            text=_clean(page.get_text('text'))
            for m in PCE.finditer(text):
                # The four measurements must belong to a compact paragraph,
                # not disconnected performance results from a whole page.
                start=max(0,m.start()-180);end=min(len(text),m.end()+220)
                paragraph=text[start:end]
                hits=[]
                for pat in (VOC,JSC,FF):
                    opts=[(abs(start+k.start()-m.start()),k) for k in pat.finditer(paragraph)]
                    if not opts:break
                    hits.append(min(opts,key=lambda z:z[0])[1])
                if len(hits)!=3:continue
                vals=_valid(float(m.group(1)),float(hits[0].group(1)),float(hits[1].group(1)),float(hits[2].group(1)))
                if vals is None:continue
                # Limit evidence to a complete local statement; device labels
                # generally appear on either side of the performance quartet.
                evidence=text[max(0,m.start()-210):min(len(text),m.end()+190)]
                lead=text[max(0,m.start()-180):m.start()]
                # Restrict treatment/control classification to the specific
                # clause containing this PCE, not the neighboring device's
                # sentence in the same paragraph.
                lead=re.split(r'(?<=[.!?])\s+(?=[A-Z])',lead)[-1]
                role='control' if re.search(r'(?i)\b(?:untreated|unmodified|control|reference|without|w/o)\b',lead) else ('modified' if re.search(r'(?i)\b(?:treated|treatment|modified|optimized|champion|with)\b',lead) else 'unspecified')
                direction='reverse' if re.search(r'(?i)\b(reverse|backward|rev(?:erse)?\s+scan)\b',evidence) and not re.search(r'(?i)forward.{0,35}reverse|reverse.{0,35}forward',evidence) else 'unspecified'
                out.append(dict(values=vals,source_file=Path(pdf).name,source_page=pi+1,
                    source_type='COMPLETE_TEXT_JV',measured_role=role,scan_direction=direction,evidence=evidence,offset=m.start()))
    # Same source/values from repeated text are identical candidates.
    uniq={}
    for c in out:
        k=(c['source_page'],tuple(c['values'].values()))
        uniq.setdefault(k,c)
    return list(uniq.values())

def _role(label,context):
    label=label.lower();text=context.lower()
    # Control aliases only when the figure identifies a controlled comparison.
    baseline=bool(re.search(r'\b(?:control|reference|untreated|unmodified|without|w/o|pristine)\b',label))
    modified=bool(re.search(r'\b(?:treated|modified|with|optimized)\b',label)) and not baseline
    if baseline:return bool(re.search(r'\b(?:control|reference|untreated|unmodified|without|w/o|pristine)\b',text)) and not re.search(r'\b(?:after|with)\s+\w[\w-]*\s+treatment\b',text)
    if modified:return bool(re.search(r'\b(?:after|with|treated|modified|optimized|champion)\b',text)) and not bool(re.search(r'\b(?:untreated|control|without|w/o)\s+(?:device|cell|sample)',text))
    return False

def _label_score(label,c):
    """Match publication-local device identity, using only text evidence."""
    label=canonical_scan_label(label)[0];ctx=c['evidence'];base=canonical_key(label)
    import difflib
    # Material labels, including @, must match explicitly if printed.
    strict=re.sub(r'(?i)^(?:control|reference|treated|with|without|w/o|unmodified)\s+','',label).strip()
    core=canonical_key(strict)
    row_control=bool(re.search(r'(?i)\b(?:control|reference|untreated|unmodified|without|w/o)\b',label))
    row_modified=bool(re.search(r'(?i)\b(?:treated|modified|with|optimized)\b',label)) and not row_control
    src_role=c.get('measured_role','unspecified')
    if src_role=='control' and row_modified:return 0
    if src_role=='modified' and row_control:return 0
    role_bonus=5 if (src_role=='control' and row_control) or (src_role=='modified' and row_modified) else 0
    if core and len(core)>3 and core in canonical_key(ctx):return 4+role_bonus
    # Avoid treating 'with' and 'without' as identities if chemical/method
    # suffix from that publication is absent from evidence.
    role=_role(label,ctx)
    if role:
        # A labeled treatment identifier must also occur.
        important=re.findall(r'[A-Za-z][\w-]{3,}',strict)
        if important and not any(canonical_key(token) in canonical_key(ctx) for token in important):return 0
        return 2+role_bonus
    return 0

def _extract_figure_labels(pdf,labels,max_pages=14):
    # One OCR pass on pages with image or vector drawings; scan only pages
    # likely to contain a J-V plot. No hardcoded publication name/page index.
    from stability_first_figure import _ocr,_image
    out=[]
    with fitz.open(pdf) as doc:
        index=[]
        for i,p in enumerate(doc):
            text=p.get_text('text')
            if (p.get_images() or len(p.get_drawings())>100) and (len(text)<160 or re.search(r'(?i)\bFig\.?\s*\d+|j[–-]?v|current density|voltage',text)):
                index.append(i)
        for pi in index[:max_pages]:
            page=doc[pi]
            try:
                rgb=_image(page,scale=2.5);words=_ocr(rgb)
                text=' '.join(w['t'] for w in words)
                if not re.search(r'(?i)\bvoltage\b',text):continue
                # Source-printed annotations have a complete named PCE on the
                # SAME image, unlike ambiguous boxplot medians or MPP output.
                pattern=re.compile(r'(?i)([A-Za-z][A-Za-z0-9@_/().-]{1,45})\s*[:=]\s*~?\s*(\d{1,2}(?:\.\d+)?)\s*%')
                for m in pattern.finditer(text):
                    pct=float(m.group(2));name=m.group(1)
                    if not 1<pct<40:continue
                    matches=[l for l in labels if canonical_key(l)==canonical_key(name)]
                    if len(matches)!=1:continue
                    out.append(dict(device=matches[0],values={'pce0':pct},source_file=Path(pdf).name,
                        source_page=pi+1,source_type='FIGURE_NAMED_JV_EFFICIENCY',
                        scan_direction='unspecified',evidence=m.group(0)))
            except Exception:continue
    return out

def recover(rows,main_pdf,supplements=(),include_figure=True):
    """Add source-provenanced complete J-V sets and provisional named PCE.

    Explicit reverse measurement remains authoritative. Never use boxplot
    median if a full measurement is already available. Conflicting values
    are documented and left unmodified.
    """
    candidates=[]
    for path in (main_pdf,*supplements):
        if Path(path).suffix.lower()!='.pdf':continue
        try:candidates.extend(_extract_prose(path))
        except Exception:pass
    if include_figure:
        try:candidates.extend(_extract_figure_labels(main_pdf,[r.get('device_category','') for r in rows]))
        except Exception:pass
    for row in rows:
        label=str(row.get('device_category_original') or row.get('device_category') or '')
        available=[]
        for c in candidates:
            if 'device' in c:
                score=5 if canonical_key(c['device'])==canonical_key(label) else 0
            else:score=_label_score(label,c)
            if score>0:available.append((score,c))
        available.sort(key=lambda x:(x[0],len(x[1]['values']),x[1]['scan_direction']=='reverse'),reverse=True)
        for score,c in available:
            vals=c['values']
            complete=all(k in vals for k in ('pce0','voc0','jsc0','ff0'))
            selection=str(row.get('jv_selected_scan_direction') or '')
            if selection=='reverse' and c['scan_direction']!='reverse':continue
            # Only a complete coherent source row may replace other values.
            if complete:
                # A complete, source-linked narrative quartet from the
                # publication must not be silently replaced by another
                # unqualified measurement (e.g., a certified device vs. a
                # champion cell). Preserve reverse-scan priority.
                if str(row.get('narrative_jv_status','')).startswith('SOURCE_LINKED_COMPLETE_SET') and selection!='reverse':
                    row.setdefault('pv_alternative_measurement_review',c.get('source_type'))
                    continue
                if selection=='reverse' and c['scan_direction']=='reverse':continue
                for k,v in vals.items():row[k]=v
                row['jv_selected_measurement_source']=f"{c['source_file']} p.{c['source_page']} {c['source_type']}"
                row['jv_scan_selection_status']='SOURCE_COMPLETE_JV_SCAN_'+c['scan_direction'].upper()
                row['jv_selected_scan_direction']=c['scan_direction']
            elif 'pce0' in vals and c.get('source_type')=='FIGURE_NAMED_JV_EFFICIENCY':
                value=vals['pce0'];other=[row.get(k) for k in ('voc0','jsc0','ff0')]
                old=row.get('pce0');accepted=False
                if selection!='reverse':
                    if any(v is None for v in other):
                        # A named, directly printed J-V efficiency is better
                        # than an unassigned graphical/boxplot estimate.
                        accepted=True
                    else:
                        expected=float(other[0])*float(other[1])*float(other[2])/100
                        if abs(expected-value)<=max(.8,.045*value) and (
                            old is None or abs(expected-value)+.1<abs(expected-float(old))):
                            accepted=True
                if accepted:
                    if old is not None and abs(float(old)-value)>.15:
                        row['pce0_previous_value']=old
                        row['pce0_previous_source']=row.get('pce0_source') or 'PREVIOUS_EXTRACTION'
                    row['pce0']=value
                    row['pce0_source']=f"{c['source_file']} p.{c['source_page']} {c['source_type']}"
                    row['jv_scan_selection_status']='EXPLICIT_FIGURE_JV_PCE_SCAN_UNSPECIFIED'
                else:
                    row['figure_named_pce_candidate']=value
                    row['figure_pce_conflict_status']='KEPT_PREEXISTING_REVERSE_OR_COHERENT_COMPLETE_JV'
            elif row.get('pce0') is None and 'pce0' in vals:
                row['pce0']=vals['pce0'];row['pce0_source']=f"{c['source_file']} p.{c['source_page']} {c['source_type']}"
            row['stability_first_pv_evidence']=c['evidence'][:450]
            break
    return candidates
