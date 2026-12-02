"""Publication-independent inventory of distinct stability figure panels.

Inventory is evidence, not a digitized time series. No inference that a missing
panel's curve has been recovered. Inferred ISOS equivalence is distinguished
from a protocol explicitly reported by the authors.
"""
from __future__ import annotations
import re, csv, json
from pathlib import Path
import fitz
from isos_protocol_reconciliation import _figure_caption, _split_caption, classify

FIG = re.compile(r'\b(?:Fig\.?|Figure)\s*(\d+)\s*[.:|]',re.I)
STABILITY = re.compile(r'(?i)(?:\b(?:light|thermal|device|operational|long[ -]?term|shelf)\s+stability\b|\bstability\s+tests?\b|\b(?:ageing|aging|degradation|retention|damp[ -]?heat|outdoor\s+(?:testing|stability)|light[ -]?soak|MPP\s+tracking|storage\s+tests?|stored\s+in\s+dark)\b)')
HEAT = re.compile(r'\b(?:damp[ -]?heat|humidity|85\s*%\s*RH)\b',re.I)


def _supporting_conditions(text, phrase):
    """Only locate methods evidence associated with the same stress mode."""
    if HEAT.search(phrase):
        m=re.search(r'(?is)(?:for\s+)?damp[ -]?heat\s+tests?\s*[,;:]?(.{0,360})',text)
        if m:
            span=m.group(0)
            if re.search(r'85\s*(?:°|º|o)?\s*C',span,re.I) and re.search(r'85\s*%\s*RH|85\s*%\s*relative\s+humidity',span,re.I):
                return span
    return ''




def _category_occurs(category, phrase):
    """Match a full source category, not a substring within another stack."""
    name=str(category or '').strip()
    if len(name)<3:return False
    rx=r'(?<![a-zA-Z0-9/])'+re.escape(name).replace(r'\ ',r'\s+')+r'(?![a-zA-Z0-9])'
    return bool(re.search(rx,phrase,re.I))


def _study_panel(s):
    label=str(s.get('subplot_label') or '').strip(' ()').lower()
    if len(label)==1 and label.isalpha():return label
    m=re.search(r'(?i)\bfigure\s+panel\s+\(?([a-z])\)?\b',str(s.get('figure') or ''))
    return m.group(1).lower() if m else None


def _linked_studies(row, panel, page):
    try:studies=json.loads(row.get('stability_data_json') or '[]')
    except (ValueError,TypeError):return []
    return [s for s in studies if _study_panel(s)==panel and str(s.get('page'))==str(page)]


def protocol_inventory(pdf, rows=()):
    records=[]
    with fitz.open(pdf) as doc:
        full='\n'.join(p.get_text('text') for p in doc)
        for page in doc:
            text=page.get_text('text')
            cap=_figure_caption(text)
            if not cap:continue
            # Do not let a following numbered Results section become part
            # of the preceding figure caption and contaminate panel labels.
            cap=re.split(r'(?m)\n\s*\d+(?:\.\d+)+\s+[A-Z]',cap,maxsplit=1)[0]
            head=FIG.search(cap)
            figure=head.group(1) if head else '?'
            panels=_split_caption(cap)
            if not panels and STABILITY.search(cap):panels={'?':cap}
            for tag,phrase in panels.items():
                if not STABILITY.search(phrase):continue
                source=phrase+' '+_supporting_conditions(full,phrase)
                result=classify(source)
                if HEAT.search(phrase) and 'damp' in phrase.lower():
                    if re.search(r'85\s*(?:°|º|o)?\s*C',source,re.I) and re.search(r'85\s*%\s*RH|85\s*%\s*relative',source,re.I):
                        result.update(protocol='ISOS-D-3',basis='INFERRED_FROM_PANEL_PLUS_METHODS')
                matching=[r for r in rows if _category_occurs(r.get('device_category'),phrase)]
                linked=[r for r in matching if _linked_studies(r,tag,page.number+1)]
                records.append(dict(source_file=Path(pdf).name,page=page.number+1,
                    figure=figure,panel=tag,protocol=result['protocol'],
                    assignment_basis=result['basis'],evidence=source[:900],
                    source_category_labels=json.dumps([str(r.get('device_category')) for r in matching],ensure_ascii=False),
                    curve_linkage_verified=bool(linked),linked_category_count=len(linked),
                    curve_linked_category_labels=json.dumps([str(r.get('device_category')) for r in linked],ensure_ascii=False),
                    coverage_status='DIGITIZED_PANEL_LINKED' if linked else 'PANEL_EVIDENCE_NO_VERIFIED_NUMERICAL_CURVE'))
    # The production pipeline can set missing_curve=False after confirming
    # an actual digitized series mapped to this panel and category.
    return records


def save(records,destination):
    cols=['source_file','page','figure','panel','protocol','assignment_basis',
          'evidence','source_category_labels','curve_linkage_verified','linked_category_count',
          'curve_linked_category_labels','coverage_status']
    with open(destination,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(records)
