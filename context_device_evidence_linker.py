"""Publication-local, architecture-aware PV evidence linking (v18.7.5.12).

No DOI, figure number, formulation name, or measured values are hard-coded.
Evidence has a source figure/section, architecture, role, source page, scan,
and field provenance. Never edits stability time series or ISOS/T80 models.

Explicitly measured source measurements outrank graph digitizations. A plot
candidate is promoted only when it is uniquely tied to a device through the
existing local legend and the physics fit supplies a complete quartet.
"""
from __future__ import annotations
import json, re, math
from pathlib import Path
import fitz

FIELDS=('pce0','voc0','jsc0','ff0')
NUM=r'(\d{1,3}(?:\.\d+)?)'
CONTROL=re.compile(r'\b(?:control|reference|pristine|untreated|unmodified|without|w/o)\b',re.I)
TREAT=re.compile(r'\b(?:treat(?:ed|ment)?|modified|passivat(?:ed|ion)|incorporat(?:ed|ion)|optimized|with)\b',re.I)
TANDEM=re.compile(r'\b(?:tandem|multi[- ]?junction|2[- ]?terminal|two[- ]?terminal|\b2\s*T\b|PTSCs?)\b',re.I)
SINGLE=re.compile(r'\b(?:single[- ]?junction|narrow[- ]?bandgap\s+(?:single|solar|PSC)|\bNBG\s+PSCs?\b|one[- ]?junction)\b',re.I)
FIG=re.compile(r'\b(?:fig(?:ure)?\.?\s*)(\d+)\s*\|',re.I)
REF=re.compile(r'\b(?:fig(?:ure)?\.?\s*)(\d+)\s*([a-z])?',re.I)
SCAN_R=re.compile(r'\b(?:reverse|backward|reverse scan|backward scan)\b',re.I)
SCAN_F=re.compile(r'\b(?:forward|forward scan)\b',re.I)

def normalized(text):
    s=str(text or '').replace('−','-').replace('–','-').replace('ﬁ','fi').replace('ﬂ','fl')
    s=re.sub(r'(?<=\w)-\s*\n\s*(?=\w)','',s)
    s=re.sub(r'\s+',' ',s)
    return s.strip()

def architecture(text):
    a=bool(TANDEM.search(text));b=bool(SINGLE.search(text))
    return 'tandem' if a and not b else 'single_junction' if b and not a else None

def role(label, all_labels):
    name=normalized(label)
    if CONTROL.search(name):return 'control'
    if re.search(r'\b(?:with|treated|modified|passivated|optimized)\b',name,re.I):return 'modified'
    # An unqualified modifier name can be given a treated role if the only
    # competing label in THIS architecture is an explicit control.
    others=[normalized(x) for x in all_labels if normalized(x)!=name]
    if others and all(CONTROL.search(x) for x in others):return 'modified'
    return None

def _line_context(doc):
    pages=[];figures=[];sections=[]
    for page in doc:
        raw=page.get_text('text',sort=False)
        clean=normalized(raw)
        pages.append(clean)
        for m in FIG.finditer(clean):
            segment=clean[m.start():min(len(clean),m.start()+650)]
            # Captions may contain both architectures; use the first clause.
            local=segment[:300]
            figures.append(dict(number=m.group(1),page=page.number+1,
                                architecture=architecture(local),caption=local))
        for m in re.finditer(r'(?i)(?:performance and stability|device performance|photovoltaic performance).{0,110}',clean):
            excerpt=clean[m.start():m.end()]
            if architecture(excerpt):
                sections.append(dict(page=page.number+1,offset=m.start(),architecture=architecture(excerpt),text=excerpt))
    return pages,figures,sections

def _arch_context(text,offset,page,figures,sections):
    # A cited figure is stronger than a remote paragraph or page reference.
    scope=text[max(0,offset-450):min(len(text),offset+220)]
    refs=list(REF.finditer(scope))
    for ref in reversed(refs):
        fs=[f for f in figures if f['number']==ref.group(1) and f['architecture']]
        if len({f['architecture'] for f in fs})==1 and fs:return fs[0]['architecture'],f'FIGURE_{ref.group(1)}'
    local=architecture(text[max(0,offset-200):min(len(text),offset+180)])
    if local:return local,'LOCAL_TEXT'
    nearby=[s for s in sections if (s['page']<page or(s['page']==page and s['offset']<=offset))]
    if nearby:
        s=nearby[-1]
        if 0<=page-s['page']<=1:return s['architecture'],'SECTION_HEADING'
    return None,'UNRESOLVED_ARCHITECTURE'

def _finite(v):
    try:
        a=float(v)
        return a if math.isfinite(a) else None
    except (ValueError,TypeError):return None

def _closure(vals):
    if not all(k in vals for k in FIELDS):return True
    p,v,j,f=[float(vals[k]) for k in FIELDS]
    # Standard 100mW/cm2 only; source-reported nonstandard irradiance requires
    # separate analysis. Reject inconsistent complete quartets, not partials.
    return p>0 and v>0 and j>0 and 0<f<=100 and abs(v*j*f/100-p)<=max(1.2,.08*p)

def _pair_candidates(pages,figures,sections,source):
    """Find comparative reported metrics linked by control-versus-modified syntax.

    Require three independent photovoltaic quantities in one local comparison
    narrative. Not designed to guess which chemical treatment is best when
    multiple distinct modified stability categories occur in a device group.
    """
    results=[]
    for pi,t in enumerate(pages,1):
        # Identify a control/comparator Voc statement. This anchors the local
        # source paragraph; Jsc and PCE must follow in the same tight window.
        voc=re.compile(r'(?i)\bV\s*O\s*C\b\s*(?:of|=|:)\s*'+NUM+r'\s*V?\s*\(\s*(?:vs\.?|versus|compared\s+to)\s*'+NUM+r'\s*V?\s*(?:for|of)\s+(?:the\s+)?(?:control|reference|untreated|pristine)')
        # Cover reported reversed order (control first, modified second) separately.
        jsc=re.compile(r'(?i)\bJ\s*S\s*C\b.{0,95}?\b(?:increased|improved|rose|changed)\s+from\s*'+NUM+r'\s+to\s*'+NUM+r'\s*mA')
        pce=re.compile(r'(?i)\b(?:champion\s+)?PCE\b\s*(?:of|=|:)\s*'+NUM+r'\s*%\s*,?\s*(?:compared\s+to|versus|vs\.?)\s*'+NUM+r'\s*%\s*(?:for\s+(?:the\s+)?(?:control|reference|untreated|pristine))?')
        for vm in voc.finditer(t):
            chunk=t[vm.start():min(len(t),vm.start()+1050)]
            jm=jsc.search(chunk);pm=pce.search(chunk)
            if not jm or not pm or jm.start()>700 or pm.start()>850:continue
            if not (re.search(r'(?i)\b(?:J[-–]?V|photovoltaic|champion|efficienc|solar\s+cell)\b',chunk[:pm.end()])):continue
            ctrl={'voc0':float(vm.group(2)),'jsc0':float(jm.group(1)),'pce0':float(pm.group(2))}
            mod={'voc0':float(vm.group(1)),'jsc0':float(jm.group(2)),'pce0':float(pm.group(1))}
            for label,vals in [('control',ctrl),('modified',mod)]:
                if not (0<vals['voc0']<=5 and 0<vals['jsc0']<=60 and 0<vals['pce0']<=60):continue
                vals['ff0']=round(100*vals['pce0']/(vals['voc0']*vals['jsc0']),4)
                if not (0<vals['ff0']<=100 and _closure(vals)):continue
                arch,basis=_arch_context(t,vm.start(),pi,figures,sections)
                results.append(dict(role=label,architecture=arch,arch_basis=basis,
                    source_page=pi,source_file=source,values=vals,
                    status='COMPARATIVE_PROSE_DERIVED_FF',scan='unspecified',
                    evidence=chunk[:min(pm.end()+80,750)]))
    return results

def _full_quartets(pages,figures,sections,source):
    """Extract complete source-prose quartet where PCE leads Voc,Jsc,FF.

    Includes cross-page continuation by extending the current page with the
    first 450 characters of the next page; does not use any known device name.
    """
    out=[]
    pat=re.compile(r'(?i)\b(?:champion|best[- ]?performing|optimized)?\s*(?:\w+\s+){0,7}?\b(?:achieved|exhibited|reached|yielded|obtained|showed)\s+(?:a\s+)?PCE\s*(?:of|=|:)\s*'+NUM+r'\s*%?(?:(?!\bPCE\b).){0,140}?\bV\s*O\s*C\s*(?:of|=|:)\s*'+NUM+r'\s*V?.{0,100}?\bJ\s*S\s*C\s*(?:of|=|:)\s*'+NUM+r'.{0,80}?\bFF\s*(?:of|=|:)\s*'+NUM+r'\s*%',re.I)
    for pi,t in enumerate(pages,1):
        extended=t+' '+(pages[pi][:450] if pi<len(pages) else '')
        for m in pat.finditer(extended):
            vals={'pce0':float(m.group(1)),'voc0':float(m.group(2)),
                  'jsc0':float(m.group(3)),'ff0':float(m.group(4))}
            if not _closure(vals):continue
            context=extended[max(0,m.start()-160):m.end()+160]
            arch,basis=_arch_context(extended,m.start(),pi,figures,sections)
            # A champion context is treated-only only in an explicit control
            # comparison or additive-treatment context, not unconditionally.
            lead=context[:min(len(context),230)]
            detected_role='control' if re.search(r'(?i)\b(?:control|untreated|reference)\s+(?:device|cell|sample)\b',lead) else ('modified' if re.search(r'(?i)\b(?:treated|modified|optimized|with\s+\S+|champion)\b',lead) else None)
            out.append(dict(role=detected_role,architecture=arch,arch_basis=basis,
                source_page=pi,source_file=source,values=vals,
                status='COMPLETE_REPORTED_PROSE',scan='reverse' if SCAN_R.search(context) and not SCAN_F.search(context) else 'unspecified',
                evidence=context[:650]))
    return out

def _figure_for_row(row,figures):
    studies=[]
    try:studies=json.loads(row.get('stability_data_json') or '[]')
    except (TypeError,ValueError):pass
    numbers=set();pages=set()
    for s in studies:
        if not isinstance(s,dict):continue
        raw=str(s.get('figure') or '')
        for m in REF.finditer(raw):numbers.add(m.group(1))
        try:pages.add(int(s.get('page')))
        except (ValueError,TypeError):pass
    for f in figures:
        if f['page'] in pages:numbers.add(f['number'])
    return numbers

def _candidate_score(row,c,figures,rows):
    arch=str(row.get('architecture') or row.get('device_architecture') or '').lower()
    if arch in ('single','single-junction'):arch='single_junction'
    if c['architecture'] and arch and c['architecture']!=arch:return -100
    if not c['architecture'] and len({str(r.get('architecture')) for r in rows})>1:return -100
    peers=[r.get('device_category') for r in rows if str(r.get('architecture'))==str(row.get('architecture'))]
    rr=role(row.get('device_category'),peers)
    if c['role'] and rr!=c['role']:return -100
    if not c['role'] and len(peers)>1:return -100
    score=5 if c['architecture']==arch and arch else 0
    if c['role']==rr and rr:score+=5
    if c['arch_basis'].startswith('FIGURE'):score+=3
    if c['source_page'] in [f['page'] for f in figures if f['number'] in _figure_for_row(row,figures)]:score+=2
    return score

def _promote(row,c):
    vals=c['values'];selected=str(row.get('jv_selected_scan_direction') or '').lower()
    if selected in ('reverse','backward') and c['scan'] not in ('reverse','backward'):
        return 0,'EXISTING_REVERSE_PRIORITY'
    if not all(k in vals and _finite(vals[k]) is not None for k in FIELDS):return 0,'INCOMPLETE_QUARTET'
    if not _closure(vals):return 0,'PHYSICS_CLOSURE_FAILURE'
    present={k:float(row[k]) for k in FIELDS if _finite(row.get(k)) is not None}
    if present:
        conflicts=[k for k,v in present.items() if abs(v-float(vals[k]))>max(.8 if k=='pce0' else .04 if k=='voc0' else 1.3 if k=='jsc0' else 4., .07*abs(v))]
        if conflicts:return 0,'CONFLICT_EXISTING_SOURCE_VALUES:'+','.join(conflicts)
    count=0
    for k in FIELDS:
        if _finite(row.get(k)) is None:
            row[k]=float(vals[k]);count+=1
            suffix='DERIVED_FROM_REPORTED_PCE_VOC_JSC' if k=='ff0' and c['status']=='COMPARATIVE_PROSE_DERIVED_FF' else c['status']
            row[k+'_source']=f"{c['source_file']} p.{c['source_page']} {suffix}"
    if count:
        row['context_jv_assignment_status']=c['status']
        row['context_jv_source_page']=c['source_page']
        row['context_jv_match_basis']=c.get('arch_basis','')+';ROLE='+str(c['role'])
        row['context_jv_scan_direction']=c['scan']
        row['context_jv_evidence_excerpt']=c['evidence'][:600]
        if not str(row.get('jv_selected_scan_direction') or ''):row['jv_selected_scan_direction']=c['scan']
        if str(row.get('jv_scan_selection_status') or '') in ('','NO_CANONICAL_DEVICE_JV_MATCH'):
            row['jv_scan_selection_status']='CONTEXT_LINKED_'+c['status']
    return count,'PROMOTED' if count else 'ALREADY_PRESENT'

def _graph_candidates(row):
    try:raw=json.loads(row.get('adaptive_jv_candidates_json') or '[]')
    except (TypeError,ValueError):return []
    seen={}
    # Never discard other valid observations just because one preferred
    # reader returned candidates. Conflicts are resolved downstream.
    try:
        local=json.loads(row.get('adaptive_jv_scan_candidates_json') or '[]')
    except (ValueError,TypeError):local=[]
    reverse=[r for r in local if isinstance(r,dict) and
             str(r.get('scan_direction') or '').lower() in ('reverse','backward') and
             str(r.get('status') or '')=='PHYSICS_ESTIMATED']
    # These already have a local plot-label match from the panel reader.
    raw=list(raw)+[dict(r,source=r.get('source'),page=r.get('page'),
             panel=r.get('panel_x'),color='scan_reverse',
             scan_direction='reverse') for r in reverse]

    for r in raw:
        if not isinstance(r,dict) or r.get('status')!='PHYSICS_ESTIMATED':continue
        v={k:_finite(r.get(k)) for k in FIELDS}
        if any(v[k] is None for k in FIELDS) or not _closure(v):continue
        ident=(r.get('source'),r.get('page'),r.get('panel'),r.get('color'))
        seen[ident]=dict(values=v,role=None,architecture=str(row.get('architecture') or '') or None,
            arch_basis='UNIQUE_SOURCE_GRAPH_LEGEND',source_page=r.get('page'),source_file=r.get('source'),
            status='GRAPH_DERIVED_SOURCE_MATCHED',scan=str(r.get('scan_direction') or 'unspecified').lower(),
            evidence=f"color={r.get('color')} panel={r.get('panel')} numerical J-V curve")
    # Distinct numerical evidence from the same source can be duplicated by
    # whole-page and panel-local readers; preserve only unique quartets.
    unique={}
    for c in seen.values():
        key=(str(c['source_file']),str(c['source_page']),
             tuple(round(c['values'][k],3) for k in FIELDS))
        earlier=unique.get(key)
        if earlier is None or (c['scan']=='reverse' and earlier['scan']!='reverse'):
            unique[key]=c
    return list(unique.values())

def _select_source_graph(graph, main_pdf):
    """Select one source-local graph only with unambiguous provenance.

    Reverse scan has priority only when uniquely observed. When multiple
    observations reflect different source figures, prefer one explicitly
    matched main-article figure over supplementary alternatives, but mark
    the cross-source disagreement for review. No DOI or numerical targets.
    """
    if not graph:
        return None, 'NO_COMPLETE_SOURCE_MATCHED_GRAPH'
    if len(graph)==1:
        return graph[0], 'UNIQUE_SOURCE_GRAPH'
    reverse=[c for c in graph if c['scan'] in ('reverse','backward')]
    if len(reverse)==1:
        return reverse[0], 'UNIQUE_REVERSE_SOURCE_GRAPH'
    if len(reverse)>1:
        return None, 'MULTIPLE_REVERSE_SCAN_CANDIDATES_REVIEW_REQUIRED'
    main_name=Path(main_pdf).name.casefold()
    main=[c for c in graph if Path(str(c.get('source_file') or '')).name.casefold()==main_name]
    if len(main)==1:
        other=[c for c in graph if c is not main[0]]
        # Prefer the source figure only when all alternatives come from
        # supplements. Two ambiguous main-paper plots are not resolvable.
        if other and all(Path(str(c.get('source_file') or '')).name.casefold()!=main_name for c in other):
            return main[0], 'UNIQUE_MAIN_ARTICLE_GRAPH_SUPPLEMENT_ALTERNATIVES_REVIEW_REQUIRED'
    return None, 'MULTIPLE_PLOT_CANDIDATES_REVIEW_REQUIRED'


def _share_same_formulation_quartets(rows):
    """Reuse a measured quartet across distinct stability-test records.

    Device identity must agree exactly within the publication on formulation,
    architecture, contacts, and active area where supplied. Never combine
    metrics from different donors or export a champion/axis label as a device.
    A distinct source measurement is not fabricated for the second trace.
    """
    try:
        from source_category_reconcile import is_non_device_label
    except ImportError:
        def is_non_device_label(_): return False
    identity_fields=('architecture','absorber_formula','perovskite_type',
                     'etl','htl','electron_transport_layer','hole_transport_layer',
                     'contact_type','passivation','passivation_agent',
                     'active_area_cm2','device_area_cm2','area_cm2')
    def compatible(a,b):
        for k in identity_fields:
            x=str(a.get(k) or '').strip().casefold()
            y=str(b.get(k) or '').strip().casefold()
            if x and y and x!=y:return False
        return True
    def fingerprint(r):
        return tuple(round(float(r[k]),5) for k in FIELDS)
    result=0
    for dest in rows:
        if all(_finite(dest.get(k)) is not None for k in FIELDS):continue
        name=normalized(dest.get('device_category')).casefold()
        if not name or is_non_device_label(name):continue
        donors=[]
        for src in rows:
            if src is dest or normalized(src.get('device_category')).casefold()!=name:continue
            if not compatible(src,dest):continue
            if any(_finite(src.get(k)) is None for k in FIELDS):continue
            if not _closure({k:float(src[k]) for k in FIELDS}):continue
            # Don't convert a population median, statistical approximation, or
            # another incomplete/provisional source into a universal quartet.
            provenance=' '.join(str(src.get(k+'_source') or '') for k in FIELDS)
            if any(not str(src.get(k+'_source') or '').strip() for k in FIELDS):continue
            if re.search(r'(?i)box.?plot|median|population|statistical',provenance):continue
            donors.append(src)
        variants={fingerprint(r) for r in donors}
        if len(variants)!=1:
            if len(variants)>1:dest['same_formulation_jv_status']='CONFLICTING_SOURCE_QUARTETS_REVIEW_REQUIRED'
            continue
        # Conflicts in any current values prevent copying an entire set.
        donor=donors[0]
        if any(_finite(dest.get(k)) is not None and abs(float(dest[k])-float(donor[k]))>
               max(.6 if k=='pce0' else .03 if k=='voc0' else .8 if k=='jsc0' else 3.,.05*abs(float(donor[k])))
               for k in FIELDS):
            dest['same_formulation_jv_status']='CONFLICT_EXISTING_NUMERIC_DATA'
            continue
        for k in FIELDS:
            if _finite(dest.get(k)) is None:
                dest[k]=float(donor[k])
                dest[k+'_source']=str(donor[k+'_source'])+'; SAME_FORMULATION_SHARED_WITH_STABILITY_TRACE'
                result+=1
        dest['same_formulation_jv_status']='SAME_FORMULATION_SOURCE_QUARTET_REUSED'
        dest['same_formulation_jv_review_required']=True
    return result


def recover(rows,main_pdf,supplements=()):
    """Mutate PV fields only, return per-source diagnostics; no stability edits."""
    result={'candidate_count':0,'graph_candidates':0,'filled_cells':0,'ambiguous':0,'failures':0}
    if not rows:return result
    candidates=[];figures=[]
    for path in (main_pdf,*supplements):
        if str(path).lower().endswith('.pdf') and Path(path).is_file():
            try:
                with fitz.open(path) as doc:
                    pages,fs,sections=_line_context(doc)
                    figures+=fs
                    candidates+=_pair_candidates(pages,fs,sections,Path(path).name)
                    candidates+=_full_quartets(pages,fs,sections,Path(path).name)
            except (OSError,ValueError) as exc:
                result['failures']+=1
    result['candidate_count']=len(candidates)
    # Calculate every candidate-to-row edge before promoting any value.
    # One numerical quartet cannot populate two categories just because both
    # have generic treated aliases; only its unique strongest edge is eligible.
    edge_scores=[[ _candidate_score(row,c,figures,rows) for row in rows ] for c in candidates]
    unique_owner={}
    for ci, scores in enumerate(edge_scores):
        best=max(scores) if scores else -100
        winners=[ri for ri,z in enumerate(scores) if z==best and z>=8]
        if len(winners)==1:unique_owner[ci]=winners[0]
    for ri,row in enumerate(rows):
        eligible=[]
        for ci,c in enumerate(candidates):
            score=edge_scores[ci][ri]
            if unique_owner.get(ci)==ri:eligible.append((score,c))
        # Strongest-scoring source candidates may be duplicates or contradictory.
        # All candidates are retained for traceable review.
        if eligible:
            eligible.sort(key=lambda x:x[0],reverse=True)
            best=eligible[0][0]
            top=[x[1] for x in eligible if x[0]==best]
            fingerprints={tuple(round(c['values'][k],3) for k in FIELDS) for c in top}
            if len(fingerprints)==1:
                n,status=_promote(row,top[0]);result['filled_cells']+=n
            else:
                status='AMBIGUOUS_MULTIPLE_SOURCE_QUARTETS';result['ambiguous']+=1
            row['context_jv_text_diagnostic']=status
        else:row['context_jv_text_diagnostic']='NO_ARCHITECTURE_ROLE_LINKED_TEXT_QUARTET'
        graph=_graph_candidates(row)
        result['graph_candidates']+=len(graph)
        chosen,why=_select_source_graph(graph,main_pdf)
        if chosen is not None:
            n,status=_promote(row,chosen);result['filled_cells']+=n
            row['context_jv_graph_diagnostic']=status if why=='UNIQUE_SOURCE_GRAPH' else why+';'+status
            if n:row['context_jv_graph_review_required']=True
        else:
            row['context_jv_graph_diagnostic']=why
            if len(graph)>1:result['ambiguous']+=1
    result['same_formulation_shared_cells']=_share_same_formulation_quartets(rows)
    result['filled_cells']+=result['same_formulation_shared_cells']
    return result
