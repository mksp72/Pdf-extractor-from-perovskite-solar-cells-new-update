"""General source-only recovery of tabulated photovoltaic statistical means.

Use only when the device identity exactly matches a stability category, the
absorber is identifiable in both main publication and supplementary table,
and no champion/reverse measurement already exists for the same row.
No DOI, author, molecule, filename or numerical result is embedded.
"""
import re
from pathlib import Path
import fitz

from pv_identity_last_pass import alias

_FIELDS=('voc0','jsc0','ff0','pce0')
NUM = re.compile(r'^\s*(\d+(?:\.\d+)?)\s*(?:[±\u00b1]\s*\d+(?:\.\d+)?)?\s*$')

def _canon(s):
    return re.sub('[^a-z0-9]','',str(alias(s) or '').casefold())

def _absorber_formula(t):
    # Look for an explicitly specified absorber; never infer from a reference.
    m=re.search(r'\b(?:composition\s+of|composition\s+|absorber\s+(?:of|is)|adopted\s+[^.]{0,75}?composition\s*)\s*\(?([A-Z][A-Za-z0-9().\u2212\u207b\u2080-\u2089]{6,70})\)?',t,re.I)
    return _canon(m.group(1)) if m else None

def _tabulated_stat_rows(t):
    # Recognize a table from its scientific header, not article identity.
    for m in re.finditer(r'(?im)^\s*(?:Supplementary\s+)?Table\s+\d+\s*[|.:]\s*[^\n]*(?:photovoltaic|device performance|J.?V parameters)',t):
        tail=t[m.start():m.start()+4500]
        tail=re.split(r'(?im)^\s*(?:Supplementary\s+)?Table\s+\d+\s*[|.:]',tail[50:],maxsplit=1)[0]
        if not all(re.search(r'(?i)\b'+x+r'\b',tail[:650]) for x in ('Voc','Jsc','FF','PCE')):continue
        lines=[x.strip() for x in tail.splitlines() if x.strip()]
        for i,line in enumerate(lines):
            if i+4>=len(lines):break
            if not re.fullmatch(r'[A-Za-z][A-Za-z0-9 +/\-]{1,42}',line):continue
            if re.fullmatch(r'[A-Za-z][\w+\-/]{2,40}',line):
                vals=[]
                for x in lines[i+1:i+5]:
                    nm=NUM.match(x)
                    if not nm:break
                    vals.append(float(nm.group(1)))
                if len(vals)!=4:continue
                voc,jsc,ff,pce=vals
                if not (0.25<voc<2.1 and 0<jsc<55 and 20<ff<=100 and 0<pce<40):continue
                if abs(voc*jsc*ff/100-pce)>max(.9,pce*.07):continue
                yield line,dict(zip(_FIELDS,vals)),lines[max(0,i-3):i]

def recover(rows,main_pdf,supplement_paths):
    if not rows or not supplement_paths:return 0
    try:
        with fitz.open(main_pdf) as doc:
            maintext=' '.join(p.get_text() for p in list(doc)[:min(5,len(doc))])
    except Exception:return 0
    main_absorber=_absorber_formula(maintext)
    if not main_absorber:return 0
    applied=0
    for path in supplement_paths:
        path=Path(path)
        if not path.is_file() or path.suffix.lower()!='.pdf':continue
        with fitz.open(path) as doc:
            for n,page in enumerate(doc,1):
                text=page.get_text('text',sort=False)
                for label,data,preceding in _tabulated_stat_rows(text):
                    # Require exact stability device identity, not substring / suffix.
                    matches=[r for r in rows if _canon(r.get('device_category'))==_canon(label)]
                    if len(matches)!=1:continue
                    row=matches[0]
                    if any(row.get(k) not in (None,'') for k in _FIELDS):continue
                    # The absorber block near the table row must explicitly match
                    # the article's active absorber: multiple compositions often share a table.
                    nearby=' '.join(preceding)
                    if main_absorber not in _canon(nearby) and main_absorber not in _canon(text[max(0,text.find(label)-150):text.find(label)]):
                        continue
                    for key,value in data.items():
                        row[key]=value
                        row[key+'_source']=f'{path.name} p.{n}'
                    row['jv_measurement_type']='published_statistical_mean_not_champion'
                    row['jv_selected_scan_direction']='unreported'
                    row['jv_selected_measurement_source']=f'{path.name} p.{n} statistical table'
                    applied+=4
    return applied
