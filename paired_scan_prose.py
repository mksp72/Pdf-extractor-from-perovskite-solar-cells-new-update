"""Publication-neutral paired photovoltaic prose recovery.

Parses nearest device-category clauses containing physically grouped Voc/Jsc/
FF/PCE measurements and explicit forward/reverse scan order. No DOI/title,
chemical name, page or experimental number is stored here.
"""
from __future__ import annotations
import re
from pathlib import Path
import fitz

METRIC=re.compile(r'(?<![A-Za-z0-9])(?:V\s*[_ ]?OC|J\s*[_ ]?SC|PCE|F\s*F)(?![A-Za-z0-9])',re.I)
NUM=re.compile(r'(?<![\w.])(?:\d+(?:\.\d+)?)')
KEY={'VOC':'voc0','JSC':'jsc0','FF':'ff0','PCE':'pce0'}

def _metric(t):return re.sub('[^A-Z]','',t.upper())

def _value_tokens(txt,kind):
    arr=[]
    for m in NUM.finditer(txt):
        v=float(m.group());
        if kind=='VOC' and .3<=v<=2.2:arr.append(v)
        elif kind=='JSC' and 5<=v<=55:arr.append(v)
        elif kind=='FF' and 25<=v<=100:arr.append(v)
        elif kind=='PCE' and 1<=v<=45:arr.append(v)
        if len(arr)>=2:break
    return arr

def _set_from_clause(clause,preceding):
    m=list(METRIC.finditer(clause))
    if len(m)<4:return None
    result={}
    for i,x in enumerate(m):
        kind=_metric(x.group())
        if kind not in KEY or kind in result:continue
        tail=clause[x.end():(m[i+1].start() if i+1<len(m) else len(clause))]
        vals=_value_tokens(tail,kind)
        if len(vals)<2:return None
        result[kind]=vals[:2]
    if set(result)!=set(KEY):return None
    pre=preceding.lower()
    rev_first=bool(re.search(r'reverse\s+(?:and|/|&)\s+forward',pre))
    fwd_first=bool(re.search(r'forward\s+(?:and|/|&)\s+reverse',pre))
    if not(rev_first or fwd_first):return None
    index=0 if rev_first else 1
    data={KEY[k]:result[k][index] for k in KEY}
    v,j,f,p=data['voc0'],data['jsc0'],data['ff0'],data['pce0']
    if abs((v*j*f/100)-p)>max(.9,.09*p):return None
    data['jv_scan_source']='REVERSE_FROM_EXPLICIT_SCAN_ORDER'
    return data

def recover(rows, main_pdf, supplements=()):
    found=[]
    # A sentence may span multiple PDF text lines; merge whitespace but never
    # merge different figure columns or source publications into one clause.
    for path in [Path(main_pdf),*[Path(x) for x in supplements]]:
        if path.suffix.lower()!='.pdf':continue
        with fitz.open(path) as doc:
            for page in doc:
                text=re.sub(r'\s+',' ',page.get_text('text')).replace('ﬁ','fi').replace('ﬂ','fl')
                if not re.search(r'(?i)reverse|backward',text):continue
                for row in rows:
                    name=str(row.get('device_category') or '').strip()
                    if len(name)<2:continue
                    alias=re.compile(r'(?<![a-zA-Z0-9])'+re.escape(name)+r'(?![a-zA-Z0-9])',re.I)
                    for hit in alias.finditer(text):
                        # Avoid accidentally borrowing another category's data:
                        # require the four grouped metrics in the same clause.
                        after=text[hit.end():hit.end()+420]
                        clause=after.split(';',1)[0]
                        # Cut at another named category even if semicolon absent.
                        others=[]
                        for other in rows:
                            n=str(other.get('device_category') or '')
                            if n.casefold()==name.casefold() or len(n)<2:continue
                            z=re.search(r'(?<![\w])'+re.escape(n)+r'(?![\w])',clause,re.I)
                            if z and z.start()>40:others.append(z.start())
                        if others:clause=clause[:min(others)]
                        data=_set_from_clause(clause,text[max(0,hit.start()-1350):hit.start()])
                        if not data:continue
                        candidate={**data,'source_file':path.name,'source_page':page.number+1,'device_category':name}
                        found.append(candidate)
                        # Do not override an existing measured scan pair.
                        already=(str(row.get('jv_selected_scan_direction') or '').upper() in ('REVERSE','BACKWARD')
                                 and all(row.get(k) not in (None,'') for k in KEY.values()))
                        if not already:
                            if any(row.get(k) not in (None,'') for k in KEY.values()):
                                row['preexisting_unqualified_jv_source']=str({k:row.get(k) for k in KEY.values()})
                            row.update({k:data[k] for k in KEY.values()})
                            row['jv_selected_scan_direction']='REVERSE'
                            row['jv_selected_measurement_source']=f'{path.name}:p{page.number+1}:source_prose_scan_pair'
                            row['jv_scan_selection_status']='SOURCE_GROUPED_REVERSE_SCAN'
                        else:
                            row['paired_scan_prose_candidate']=str(candidate)
                        break
    return found
