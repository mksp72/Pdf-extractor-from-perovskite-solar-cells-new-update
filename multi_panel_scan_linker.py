"""Attach panel-local forward/reverse J-V evidence to publication device rows.

No source-specific identifiers.  A valid curve is not assigned to a category
unless its *in-panel label* matches a unique category.  A forward trace does
not replace a missing reverse trace if the plot explicitly contains both.
"""
from __future__ import annotations
import json,re
from difflib import SequenceMatcher
from pathlib import Path


def _key(s):
    return re.sub(r'[^a-z0-9]+','',str(s or '').lower())


def _match(label_words,rows):
    proposals=[]
    for r in rows:
        cat=_key(r.get('device_category'))
        if len(cat)<3:continue
        scores=[]
        for word in label_words:
            key=_key(word)
            if len(key)<3:continue
            if key==cat:score=1.0
            elif len(cat)>=6 and len(key)>=6:
                score=SequenceMatcher(None,key,cat).ratio()
            else:score=0.
            if score>=.82:scores.append(score)
        if scores:proposals.append((max(scores),r))
    if not proposals:return None,'NO_SOURCE_LABEL_MATCH'
    best=max(s for s,r in proposals)
    choices=[r for s,r in proposals if s>=best-.06]
    if len(choices)!=1:return None,'AMBIGUOUS_LOCAL_DEVICE_LABEL'
    return choices[0],'SOURCE_PANEL_LOCAL_LABEL'


def attach(panel_records,rows,source):
    audit=[];count=0
    for p in panel_records:
        base=dict(source_file=Path(source).name,source_page=p.get('source_page'),
                  panel_center_x=p.get('axis_label_center'),
                  axis_status=p.get('status'),
                  forward_status=p.get('forward_status'),reverse_status=p.get('reverse_status'))
        if p.get('status')!='PANEL_READ':
            audit.append(dict(**base,stage='PANEL',status=p.get('status')))
            continue
        target,reason=_match(p.get('local_text') or [],rows)
        if target is None:
            audit.append(dict(**base,stage='DEVICE_MATCH',status=reason,
                  local_text=';'.join(p.get('local_text') or [])))
            continue
        scans=p.get('traces') or {}
        row_name=str(target.get('device_category'))
        try:old=json.loads(target.get('adaptive_jv_scan_candidates_json') or '[]')
        except (ValueError,TypeError):old=[]
        for scan,metrics in scans.items():
            entry=dict(source=Path(source).name,page=p.get('source_page'),
                   panel_x=p.get('axis_label_center'),scan_direction=scan,
                   status='PHYSICS_ESTIMATED',graph_identity_basis=reason,**metrics)
            if not any(t.get('source')==entry['source'] and
                   t.get('page')==entry['page'] and
                   t.get('panel_x')==entry['panel_x'] and
                   t.get('scan_direction')==scan for t in old):
                old.append(entry);count+=1
            audit.append(dict(**base,stage='SCAN',status='SCAN_DIGITIZED',
                   device_category=row_name,scan_direction=scan,
                   pce0=metrics.get('pce0')))
        target['adaptive_jv_scan_candidates_json']=json.dumps(old,ensure_ascii=False)
        target['jv_panel_forward_status']=str(p.get('forward_status') or '')
        target['jv_panel_reverse_status']=str(p.get('reverse_status') or '')
        # A source that plots both directions but hides the dark line behind
        # a colored stroke cannot support a defensible graphical HI.
        if 'reverse' not in scans and 'forward' in scans:
            target['jv_panel_hi_status']='REVERSE_GRAPH_NOT_INDEPENDENTLY_DIGITIZED'
        if 'forward' in scans and 'reverse' in scans:
            f=float(scans['forward']['pce0']);r=float(scans['reverse']['pce0'])
            if r>0:
                hi=100*abs(r-f)/r
                target['jv_panel_hi_status']='GRAPH_DERIVED_REVIEW_REQUIRED'
                # Retain calculated candidate; do not erase a reported HI.
                target['jv_panel_hi_candidate_pct']=round(hi,5)
                if not target.get('hi_status') or target.get('hi_status')=='NO_PAIRED_FORWARD_REVERSE_JV_PCE':
                    target['hi_reverse_pce_pct']=r
                    target['hi_forward_pce_pct']=f
                    target['hi_signed_pct']=round(100*(r-f)/r,5)
                    target['hi_absolute_pct']=round(hi,5)
                    target['hi_status']='GRAPH_DERIVED_REVIEW_REQUIRED'
                    target['hi_source']=f'{Path(source).name} p.{p.get("source_page")} local forward/reverse plot'
                # Full reverse source can be promoted by existing context graph
                # reconciler, but the forward-only scan is never substituted.
                rev=scans['reverse']
                entry=dict(source=Path(source).name,page=p.get('source_page'),
                    panel=str(p.get('axis_label_center')),color='black',
                    scan_direction='reverse',status='PHYSICS_ESTIMATED',
                    graph_identity_basis='SOURCE_PANEL_LOCAL_LABEL',
                    jv_graph_reader_version='PANEL_LOCAL_REVERSE',**rev)
                try:raw=json.loads(target.get('adaptive_jv_candidates_json') or '[]')
                except (ValueError,TypeError):raw=[]
                if not any(x.get('jv_graph_reader_version')=='PANEL_LOCAL_REVERSE' and
                        x.get('page')==entry['page'] and x.get('panel')==entry['panel'] for x in raw):
                    raw.append(entry)
                    target['adaptive_jv_candidates_json']=json.dumps(raw,ensure_ascii=False)
    return count,audit
