"""Late, additive, publication-independent optical-gap text recovery.

Operates only on stability-tested categories supplied by existing readers.
No device defaults, DOI branches, or stability-data mutations. Sources with
ambiguous device attribution remain empty for later review.
"""
from __future__ import annotations
import re
from pathlib import Path
import fitz

GAP_TERMS = re.compile(
    r'(?i)\b(?:optical\s+(?:band\s*)?gap|(?:band|energy)\s*gap|'
    r'forbidden\s+(?:band|energy|gap)|absorption\s+(?:edge|onset|threshold|energy)|'
    r'(?:conduction|valence)\s*band\s+(?:edge|minimum|maximum)|'
    r'E\s*[_-]?g\b|bandgap)\b')
EV = re.compile(r'(?<![\w.])([0-9](?:[.,][0-9]{1,4})?)\s*(?:eV|electron\s*volts?)\b', re.I)


def _name(x):
    return re.sub(r'[^a-z0-9]', '', str(x).lower())


def _source_texts(paths):
    for path in paths:
        if Path(path).suffix.lower() == '.docx':
            try:
                from docx import Document
                d=Document(str(path))
                for i,p in enumerate(d.paragraphs,1):
                    if p.text.strip():yield Path(path).name, f'paragraph {i}',p.text
                for i,t in enumerate(d.tables,1):
                    for j,row in enumerate(t.rows,1):
                        yield Path(path).name,f'table {i} row {j}',' | '.join(c.text for c in row.cells)
            except Exception:pass
        elif Path(path).suffix.lower() == '.pdf':
            try:
                with fitz.open(str(path)) as d:
                    for i,page in enumerate(d,1):
                        yield Path(path).name,f'p.{i}',page.get_text('text',sort=True)
            except Exception:pass


def recover(rows,main_pdf,supplements=()):
    """Fill missing `bandgap_ev` only when explicitly supported by local text.

    Prefer a numeric gap within 100 characters of optical gap terminology and
    an unambiguous stability-category mention in its local sentence/window.
    When multiple categories share a paragraph, don't transfer a value.
    """
    targets=[r for r in rows if r.get('bandgap_ev') in (None,'')]
    if not targets:return 0
    candidates={id(r):[] for r in targets}
    for filename,where,text in _source_texts([main_pdf,*supplements]):
        text=' '.join(text.replace('\u00ad','').replace('−','-').split())
        boundaries=list(re.finditer(r'[.!?]\s+(?=[A-Z])',text))
        for term in GAP_TERMS.finditer(text):
            sent_start=max((b.end() for b in boundaries if b.end()<=term.start()),default=0)
            sent_end=next((b.end() for b in boundaries if b.start()>=term.end()),len(text))
            context=text[sent_start:sent_end]
            values=[]
            for m in EV.finditer(context):
                gap=float(m.group(1).replace(',','.'))
                if not (0.65<=gap<=3.6):continue
                position=sent_start+m.start()
                distance=min(abs(position-term.start()),abs(position-term.end()))
                if distance<=90:values.append((distance,gap))
            if not values:continue
            close=[v for d,v in values if d<=min(d for d,v in values)+24]
            if len(set(close))!=1:continue
            gap=close[0]
            matches=[]
            for r in targets:
                label=str(r.get('device_category') or '').strip()
                if len(_name(label))<3:continue
                if re.search(r'(?<![A-Za-z0-9])'+re.escape(label)+r'(?![A-Za-z0-9])',context,re.I):
                    matches.append(r)
            if len(matches)!=1:continue
            r=matches[0]
            candidates[id(r)].append((round(gap,4),f'{filename} {where} explicit optical-gap text'))
    count=0
    for r in targets:
        options=candidates[id(r)]
        unique={v for v,s in options}
        if len(unique)==1:
            gap=next(iter(unique));r['bandgap_ev']=gap
            r['bandgap_source']='; '.join(dict.fromkeys(s for v,s in options))
            r['bandgap_method']='EXPLICIT_TEXT_MATCHED_TO_STABILITY_CATEGORY'
            count+=1
        elif len(unique)>1:
            r['bandgap_text_conflict']='MULTIPLE_SOURCE_GAPS_REQUIRE_REVIEW'
    return count
