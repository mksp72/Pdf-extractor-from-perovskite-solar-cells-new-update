"""Final, source-independent PV evidence reconciliation for stability-tested rows.

This module never creates/deletes stability categories or alters time series,
ISOS labels, T80, fitted curves, or their provenance. It searches scientific
text for coherent J-V quartets and explicitly reported common absorber gaps.
Evidence of a different population (box median vs champion J-V) is not mixed.
"""
from __future__ import annotations
import re
from pathlib import Path
from collections import defaultdict
from final_missing_gap_recovery import _source_texts, GAP_TERMS, EV
from measurement_window_pv import quartets, mentions, clean
from hysteresis_recovery import canonical_key
from pv_identity_last_pass import alias, classify

FIELDS=('pce0','voc0','jsc0','ff0')

def _canon(label):
    s=alias(label)
    # Graph markers are not part of the material/device identity.
    s=re.sub(r'^\s*(?:[—–─―\-]+\s*[oO●•○◯]\s*[—–─―\-]*|[●•○◯]\s*)','',s)
    s=re.sub(r'(?i)^\s*(?:legend|series)\s*[:=-]\s*','',s)
    s=s.replace('₂','2').replace('₃','3').replace('₄','4')
    return canonical_key(s)

def _rows_for_label(rows,label):
    name=_canon(label)
    if len(name)<2:return []
    return [r for r in rows if name in {_canon(r.get('device_category')),
                _canon(r.get('device_category_original')),
                _canon(r.get('device_category_canonical')),
                _canon(r.get('pv_matching_alias'))}]

def _role_of_label(label):
    t=str(label or '').lower().strip()
    if re.search(r'^(?:w\s*/\s*o|without|control|reference|untreated|unmodified)\b',t):return 'control'
    if re.search(r'^(?:with|treated|modified|passivated|optimized)\b',t):return 'treated'
    return None

def _role_quartets(text,rows,filename,page):
    """Resolve role-qualified complete JV statements without inventing a name.

    Only associate if there is exactly one stability category in the paper
    with that role. A treatment role is not a chemical-formulation alias.
    """
    t=clean(text); ms=mentions(t)
    pces=[m for m in ms if m['field']=='pce0']
    roles=defaultdict(list)
    for r in rows:
        role=_role_of_label(r.get('device_category'))
        if role:roles[role].append(r)
    out=[]
    for i,p in enumerate(pces):
        start=max(0,p['label_start']-140)
        # The preceding PCE block must not bleed into this one.
        if i:start=max(start,pces[i-1]['end'])
        end=min(len(t),p['end']+180)
        if i+1<len(pces) and pces[i+1]['label_start']>p['end']:
            end=min(end,pces[i+1]['label_start'])
        met={}
        for field in FIELDS:
            choices=[m for m in ms if m['field']==field and
                     (m['start']==p['start'] if field=='pce0' else p['end']<=m['start']<end)]
            values={round(m['value'],5) for m in choices}
            if len(values)!=1:break
            met[field]=values.pop()
        if len(met)!=4:continue
        expected=met['voc0']*met['jsc0']*met['ff0']/100
        if abs(expected-met['pce0'])>max(1.2,.08*met['pce0']):continue
        lead=t[start:p['label_start']]
        # Recognize explicit control/untreated and treated/process language,
        # not arbitrary champion status or an inferred material name.
        ctrl=list(re.finditer(r'(?i)\b(?:untreated|control|unmodified|reference|without|w/o)\b',lead))
        treat=list(re.finditer(r'(?i)\b(?:after\s+.{0,50}?\s+treatment|treated|modified|passivated)\b',lead))
        last_ctrl=ctrl[-1].end() if ctrl else -1
        last_treat=treat[-1].end() if treat else -1
        if last_ctrl<0 and last_treat<0:continue
        role='control' if last_ctrl>last_treat else 'treated'
        if len(roles[role])!=1:continue
        out.append(dict(row=roles[role][0],values=met,
            device_label=roles[role][0].get('device_category'),
            source_file=filename,source_page=page,scan_direction=None,
            source_excerpt=t[max(0,start):end][:500],
            measurement_kind='reported',method='source_local_device_role_quartet'))
    return out

def _text_candidates(rows,main_pdf,supplements):
    labels=list(dict.fromkeys(str(x) for r in rows
        if classify(r.get('device_category'))=='POTENTIAL_DEVICE'
        for x in (r.get('device_category'),r.get('pv_matching_alias')) if x))
    candidates=[]
    # Preserve natural reading order first: sorting text blocks spatially can
    # splice a second-column device's PCE away from its Voc/Jsc/FF sentence.
    import fitz
    for path in (main_pdf,*supplements):
        path=Path(path)
        if path.suffix.lower()!='.pdf' or not path.is_file():continue
        try:
            with fitz.open(path) as doc:
                for pi,p in enumerate(doc,1):
                    for text in dict.fromkeys((p.get_text('text',sort=False),p.get_text('text',sort=True))):
                        role_candidates=_role_quartets(text,rows,path.name,f'p.{pi}')
                        candidates.extend(role_candidates)
                        for c in quartets(text,known_labels=labels,source_file=path.name,source_page=f'p.{pi}'):
                            matches=_rows_for_label(rows,c.get('device_label'))
                            if len(matches)==1:
                                c['row']=matches[0]
                                candidates.append(c)
        except (OSError,ValueError):continue
    return candidates

def _quality(c):
    # Reverse-scanned complete J-V is preferred, otherwise an explicitly
    # coherent J-V tuple. Certified measurements are not silently combined.
    method=c.get('measurement_kind') or 'reported'
    return (c.get('scan_direction') in ('reverse','backward'),
            method=='champion', method=='reported')

def recover_complete_jv(rows,main_pdf,supplements=()):
    """Fill absent whole J-V sets, or diagnose conflicts; do not mix sets."""
    candidates=_text_candidates(rows,main_pdf,supplements)
    grouped=defaultdict(list)
    for c in candidates:grouped[id(c['row'])].append(c)
    count=0
    for r in rows:
        if classify(r.get('device_category'))!='POTENTIAL_DEVICE':continue
        options=grouped.get(id(r),[])
        if not options:continue
        # One stable row can contain repeated traces from same publication.
        options.sort(key=_quality,reverse=True)
        best=options[0];values=best['values']
        distinct={tuple(round(float(c['values'][k]),4) for k in FIELDS) for c in options}
        if len(distinct)>1:
            r['final_pv_alternative_sets_count']=len(distinct)
        existing=[k for k in FIELDS if r.get(k) not in (None,'')]
        # Preserve higher-priority reverse scans. A partial pre-existing set
        # may be completed ONLY if every existing value agrees with the same
        # complete source quartet; otherwise evidence is recorded, not merged.
        if existing:
            agreement=True
            for k in existing:
                try:
                    old=float(r[k]); now=float(values[k])
                    tol={'pce0':.20,'voc0':.025,'jsc0':.28,'ff0':.85}[k]
                    if abs(old-now)>tol:agreement=False
                except (TypeError,ValueError,KeyError):agreement=False
            if not agreement:
                r['final_pv_source_match_status']='DIFFERENT_MEASUREMENT_POPULATIONS_NOT_MIXED'
                r['final_pv_reported_quartet_candidates']=len(options)
                r['final_pv_closest_source_quartet']=str(values)
                continue
            # If existing data explicitly came from backward/reverse scan,
            # the unspecified prose tuple cannot be assumed to be that scan.
            direction=str(r.get('jv_selected_scan_direction') or '').lower()
            if direction in ('reverse','backward') and best.get('scan_direction') not in ('reverse','backward'):
                r['final_pv_source_match_status']='REVERSE_SCAN_PROTECTED'
                continue
        if any(c['values']!=best['values'] and _quality(c)==_quality(best) for c in options[1:]):
            r['final_pv_source_match_status']='CONFLICTING_COMPLETE_JV_SETS_REVIEW'
            continue
        for k in FIELDS:
            if r.get(k) not in (None,''):continue
            r[k]=round(float(values[k]),5)
            r[k+'_source']=f"COMPLETE_SOURCE_JV {best['source_file']} {best['source_page']} {best.get('measurement_kind','reported')}"
            count+=1
        r['final_pv_source_match_status']='COHERENT_SOURCE_JV_QUARTET' if not existing else 'MATCHED_PARTIAL_JV_COMPLETED_FROM_COHERENT_SET'
        r['final_pv_source_excerpt']=str(best.get('source_excerpt') or '')[:500]
    return count

def recover_shared_absorber_gap(rows,main_pdf,supplements=()):
    """Transfer a uniquely stated source Eg only within a proven common absorber.

    No blanket transfer when absorber metadata is missing, mixed or disagrees.
    A source may state multiple experimental gaps, e.g. for different cells;
    conflicting candidates always remain review-only.
    """
    targets=[r for r in rows if r.get('bandgap_ev') in (None,'')]
    if not targets:return 0
    # Shared perovskite formula is required. Matching the overall paper DOI
    # alone is NOT evidence of matching band gaps.
    by_absorber=defaultdict(list)
    for r in rows:
        formula=_canon(r.get('absorber_formula'))
        if len(formula)>=6:by_absorber[formula].append(r)
    count=0
    # Locate directly stated gaps attached to the SAME absorber formula in
    # source prose. Unlike a global paper-level Eg default, this requires a
    # local textual composition match and one nonconflicting optical gap.
    source_gaps=defaultdict(list)
    if by_absorber:
        for filename,where,text in _source_texts([p for p in (main_pdf,*supplements) if p]):
            normalized=' '.join(str(text).replace('−','-').split())
            for term in GAP_TERMS.finditer(normalized):
                left=max(0,term.start()-180);right=min(len(normalized),term.end()+180)
                region=normalized[left:right]
                vals=[]
                for match in EV.finditer(region):
                    val=float(match.group(1).replace(',','.'))
                    dist=abs(left+match.start()-term.start())
                    if 0.65<=val<=3.6 and dist<=95: vals.append(val)
                if len({round(v,3) for v in vals})!=1:continue
                for formula in by_absorber:
                    if formula in _canon(region):
                        source_gaps[formula].append((vals[0],f'{filename} {where} direct absorber-linked gap'))
    for formula,cluster in by_absorber.items():
        pending=[r for r in cluster if r.get('bandgap_ev') in (None,'')]
        if not pending:continue
        # Prefer existing explicit/50%-EQE measurements within same absorber.
        known=[]
        for r in cluster:
            val=r.get('bandgap_ev')
            try:
                val=float(val)
                if .65<val<3.6 and any(token in str(r.get('bandgap_source','')).lower() for token in
                   ('explicit','50%','cutoff','eqe','ipce','source')):
                    known.append((val,str(r.get('bandgap_source',''))))
            except (ValueError,TypeError):pass
        known+=source_gaps.get(formula,[])
        unique={round(v,3) for v,_ in known}
        if len(unique)!=1:
            if len(unique)>1:
                for r in pending:r['bandgap_reconcile_conflict']='DIFFERENT_ABSORBER_GAPS_IN_SOURCE_REVIEW'
            continue
        g=known[0][0]
        for r in pending:
            r['bandgap_ev']=round(g,4)
            r['bandgap_source']='SHARED_ABSORBER_SAME_PUBLICATION '+known[0][1]
            r['bandgap_method']='SAME_ABSORBER_SOURCE_EVIDENCE'
            count+=1
    return count

def recover(rows,main_pdf,supplements=()):
    if not rows:return {'jv_fields':0,'shared_gaps':0}
    return {'jv_fields':recover_complete_jv(rows,main_pdf,supplements),
            'shared_gaps':recover_shared_absorber_gap(rows,main_pdf,supplements)}
