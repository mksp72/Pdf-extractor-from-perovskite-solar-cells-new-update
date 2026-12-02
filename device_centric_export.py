"""Source-independent device-centered projection for extracted PV/stability evidence.

Does not digitize, fit, synthesize, or change measurement values.  Uncertain
categories are *quarantined*, not discarded; uncertain protocol attribution
remains explicit.  Same-formulation ≠ same physical specimen.
"""
from __future__ import annotations
import json,re,copy,base64,zlib
from collections import defaultdict, Counter
from pathlib import Path

PROTOCOLS=('ISOS-L-1','ISOS-L-1I','ISOS-L-2','ISOS-L-2I','ISOS-L-3',
           'ISOS-D-1','ISOS-D-1I','ISOS-D-2','ISOS-D-2I','ISOS-D-3',
           'ISOS-O-1','ISOS-O-2','ISOS-O-3','ISOS-T-1','ISOS-T-2',
           'ISOS-LC-1','ISOS-LC-2')
DIMENSIONS=('architecture','absorber_formula','perovskite_type','etl','htl',
            'electron_transport_layer','hole_transport_layer','contact_type',
            'passivation','passivation_agent','active_area_cm2')
PV=('pce0','voc0','jsc0','ff0')


def _parse(raw):
    if isinstance(raw,list):return raw
    if not raw:return []
    try:
        if isinstance(raw,str) and raw.startswith('zlib64:'):
            raw=zlib.decompress(base64.b64decode(raw[7:])).decode('utf8')
        val=json.loads(raw)
        return val if isinstance(val,list) else []
    except (ValueError,TypeError,UnicodeError,zlib.error):return []


def _token(s):return re.sub(r'[^a-z0-9]+','',str(s or '').casefold())

def _canon(s):
    s=re.sub(r'\s+',' ',str(s or '').strip())
    # Drop OCR-extracted legend decorations, not scientific name tokens.
    s=re.sub(r'^[—–-]+\s*[^a-zA-Z0-9\s]{0,2}[a-zA-Z@°]?[—–-]+\s*','',s)
    s=re.sub(r'(?i)\s+(?:MPP|MPPT|continuous\s+tracking|unencapsulated|encapsulated)\s*$','',s)
    return s.strip()


def _is_suspect(row,article_text=None):
    """Quarantine obvious axis/condition labels and OCR noise, keep chemistry.

    Figure legends sometimes have genuine material labels absent from PDF text.
    Lack of selectable source text ALONE is never reason to discard a chemistry.
    """
    name=_canon(row.get('device_category'))
    if not name:return 'EMPTY_DEVICE_CATEGORY'
    from source_label_quality import reject_reason
    quality_reason=reject_reason(name)
    if quality_reason:return quality_reason
    # Reject known non-device descriptors BEFORE text-presence or extraction-
    # method exemptions. Axis titles occur in the paper text by definition.
    # Every trace is retained in the quarantine evidence ledger.
    from source_category_reconcile import is_non_device_label
    if is_non_device_label(name):return 'NON_DEVICE_FIGURE_LABEL'
    if re.search(r'(?i)^\s*(?:J\s*\(|current\s+density|voltage\s*\(|time\s*\(|PCE\s*\()',name):
        return 'AXIS_LABEL_NOT_DEVICE'
    if re.fullmatch(r'(?i)(?:nitrogen|argon|air|ambient|room temperature|dark|sunlight|light soaking)',name):
        return 'ENVIRONMENT_NOT_DEVICE'
    method=str(row.get('extraction_method') or '')
    if not ('OCR' in method.upper() or 'RASTER_FIGURE' in method.upper()):return None
    if article_text and _token(name) in _token(article_text):return None
    if len(name.split()) >= 4 and not re.search(r'(?i)(?:control|reference|treated|with|without|w/o|target|\d|/)',name):
        return 'MULTIWORD_OCR_NOISE_REVIEW'
    # Chemical naming/treated-control roles are strong enough to RETAIN the
    # category even if the phrase appears only in graph artwork.
    # Generic morphology evidence only: uppercase abbreviations, numerical
    # formulation variants, chemical separators or ordinary comparison roles.
    # Do NOT whitelist chemistry, device names, or publications here.
    plausible=bool(re.search(r'[A-Z]{2,}|\d|[/+&:()]',name) or
                   name.casefold() in {'control','target','reference','pristine','treated','untreated'})
    if plausible and not re.search(r'[@—–]',name):return None
    if len(name.split())>=4 and not plausible:return 'MULTIWORD_OCR_NOISE_REVIEW'
    if re.search(r'[@—–]',name):return 'OCR_LEGEND_GLYPH_AMBIGUITY_REVIEW'
    if not plausible and not article_text:return 'UNVERIFIED_NONCHEMICAL_OCR_LABEL_REVIEW'
    if not plausible and article_text:return 'OCR_LABEL_UNSUPPORTED_BY_ARTICLE_TEXT_REVIEW'
    return None


def _key(row):
    return (_canon(row.get('pdf_file')).casefold(),_token(row.get('device_category')),
            *(_token(row.get(x)) for x in DIMENSIONS))


def _merge_field(dst,src,key,conflicts):
    old=dst.get(key);new=src.get(key)
    if old in (None,'') and new not in (None,''):dst[key]=copy.deepcopy(new)
    elif new not in (None,'') and old not in (None,'') and str(old)!=str(new):
        conflicts.append({'field':key,'retained':str(old)[:180],'alternative':str(new)[:180]})


def _trace_fingerprint(tr):
    # Do not conflate different measurement conditions with the same protocol.
    return (str(tr.get('pdf') or ''),str(tr.get('page') or ''),
            str(tr.get('figure') or ''),str(tr.get('subplot_label') or ''),
            str(tr.get('protocol') or ''),str(tr.get('conditions') or ''),
            str(tr.get('time_h') or '')[:300],str(tr.get('retention_pct') or '')[:300])


def _article_text(path):
    if not path:return None
    try:
        import fitz
        with fitz.open(path) as doc:
            return ' '.join(p.get_text('text') for p in doc)
    except (OSError,ValueError):return None


def project(rows,protocol_inventory=(),pdf_paths=None):
    """Return (unique device rows, experiments, quarantined categories, inventory).

    Input is never mutated. For ambiguous formulation aliases, retain separate
    device rows rather than collapsing treated/control variants.
    """
    pdf_paths=pdf_paths or {}
    # The source readers may create separate records for the same formulation
    # under different stability protocols. Reconcile only uniquely sourced,
    # same-formulation J-V quartets before category bucketing; never infer
    # values from a different device, scan, or experimental condition.
    rows=copy.deepcopy(rows)
    from formulation_jv_consistency import propagate as _propagate_formulation_jv
    _propagate_formulation_jv(rows)
    texts={}
    buckets={};quarantine=[];index={}
    for origin,r in enumerate(rows,1):
        source=str(r.get('pdf_file') or '')
        if source not in texts:texts[source]=_article_text(pdf_paths.get(source))
        reason=_is_suspect(r,texts[source])
        if reason:
            preserved=_parse(r.get('stability_data_json'))
            quarantine.append({'original_row':origin,'source_pdf':source,
               'device_category':r.get('device_category'),'reason':reason,
               'retained_trace_count':len(preserved),
               'original_row_json':json.dumps(r,default=str,ensure_ascii=False)})
            continue
        k=_key(r)
        if k not in buckets:
            base=copy.deepcopy(r)
            base['_traces']=[];base['_aliases']=set();base['_conflicts']=[]
            buckets[k]=base
            index[k]=len(index)+1
        dst=buckets[k]
        dst['_aliases'].add(str(r.get('device_category') or ''))
        for field in r:
            if field in ('stability_data_json','stability_experiment_count'):continue
            _merge_field(dst,r,field,dst['_conflicts'])
        known={_trace_fingerprint(t) for t in dst['_traces']}
        for trace in _parse(r.get('stability_data_json')):
            if not isinstance(trace,dict):continue
            fp=_trace_fingerprint(trace)
            if fp not in known:
                dst['_traces'].append(copy.deepcopy(trace));known.add(fp)
    devices=[];experiments=[]
    # Quarantine ONLY identity; never drop numerical time series. Orphan traces
    # remain recoverable in the authoritative long experiment sheet.
    for q in quarantine:
        try: source_row=json.loads(q['original_row_json'])
        except (ValueError,TypeError):continue
        for n,trace in enumerate(_parse(source_row.get('stability_data_json')),1):
            if not isinstance(trace,dict):continue
            timeline=trace.get('time_h') if isinstance(trace.get('time_h'),list) else []
            retention=trace.get('retention_pct') if isinstance(trace.get('retention_pct'),list) else []
            experiments.append({'device_uid':None,'pdf_file':q['source_pdf'],
                'device_category':q['device_category'],'experiment_index':n,
                'protocol':trace.get('protocol'),'figure':trace.get('figure'),
                'subplot_label':trace.get('subplot_label'),'source_page':trace.get('page'),
                'source_pdf':trace.get('pdf'),'point_count':len(timeline),
                'time_h_json':json.dumps(timeline,ensure_ascii=False),
                'retention_pct_json':json.dumps(retention,ensure_ascii=False),
                'full_experiment_json':json.dumps(trace,ensure_ascii=False),
                'assignment_status':'QUARANTINED_LABEL_TRACE_RETAINED',
                'identity_review_reason':q['reason'],
                'source_original_row':q['original_row']})
    for k,base in buckets.items():
        traces=base.pop('_traces')
        aliases=base.pop('_aliases')
        conflicts=base.pop('_conflicts')
        base['device_uid']=f'DEV{index[k]:05d}'
        base['device_category']=_canon(base.get('device_category'))
        base['device_category_aliases_json']=json.dumps(sorted(aliases),ensure_ascii=False)
        base['device_merge_conflicts_json']=json.dumps(conflicts,ensure_ascii=False)
        base['device_merge_status']='REVIEW_CONFLICTS' if conflicts else 'EXACT_IDENTITY_ONLY'
        base['stability_experiment_count']=len(traces)
        base['stability_data_json']=json.dumps(traces,ensure_ascii=False)
        base['device_pairing_level']='SAME_FORMULATION_NOT_PROVEN_SAME_PHYSICAL_CELL'
        per_protocol=defaultdict(list)
        for seq,t in enumerate(traces,1):
            p=str(t.get('protocol') or 'UNRESOLVED_STABILITY_MODE')
            per_protocol[p].append((seq,t))
            time=t.get('time_h');ret=t.get('retention_pct')
            if not isinstance(time,list):time=[]
            if not isinstance(ret,list):ret=[]
            experiments.append({
               'assignment_status':'DEVICE_LINKED',
               'device_uid':base['device_uid'],'pdf_file':base.get('pdf_file'),
               'device_category':base.get('device_category'),
               'architecture':base.get('architecture'),
               'experiment_index':seq,'protocol':p,
               'protocol_assignment_basis':t.get('protocol_assignment_basis'),
               'protocol_review_flags':json.dumps(t.get('protocol_review_flags',[]),ensure_ascii=False),
               'figure':t.get('figure'),'subplot_label':t.get('subplot_label'),
               'source_page':t.get('page'),'source_pdf':t.get('pdf'),
               'measurement_mode':t.get('measurement_mode'),
               'temperature_c':t.get('protocol_temperature_c'),
               'atmosphere':t.get('protocol_atmosphere'),
               'conditions':t.get('conditions'),
               'point_count':len(time),'endpoint_time_h':t.get('t_end_h') if t.get('t_end_h') is not None else (time[-1] if time else None),
               'endpoint_retention_pct':t.get('retention_last_pct') if t.get('retention_last_pct') is not None else (ret[-1] if ret else None),
               'observed_t80_h':t.get('observed_t80_h'),
               'fit_status':t.get('fit_status'),
               'quality_flags':json.dumps(t.get('digitization_quality_flags',[]),ensure_ascii=False),
               'time_h_json':json.dumps(time,ensure_ascii=False),
               'retention_pct_json':json.dumps(ret,ensure_ascii=False),
               'full_experiment_json':json.dumps(t,ensure_ascii=False),
            })
        base['protocols_with_measured_traces_json']=json.dumps(sorted(per_protocol),ensure_ascii=False)
        base['protocol_count']=len(per_protocol)
        # No arbitrary limit to experiment number: keep first in simple columns,
        # and every repeat in full JSON + long sheet.
        for p,studies in per_protocol.items():
            prefix=p.replace('ISOS-','ISOS_').replace('-','_')
            base[prefix+'_count']=len(studies)
            base[prefix+'_experiments_json']=json.dumps([t for _,t in studies],ensure_ascii=False)
            for nth,(_,t) in enumerate(studies,1):
                label=prefix+'_E'+str(nth)+'_'
                base[label+'time_h']=t.get('t_end_h') if t.get('t_end_h') is not None else (t.get('time_h') or [None])[-1]
                base[label+'retention_pct']=t.get('retention_last_pct') if t.get('retention_last_pct') is not None else (t.get('retention_pct') or [None])[-1]
                base[label+'T80_h']=t.get('observed_t80_h')
                base[label+'temperature_C']=t.get('protocol_temperature_c')
                base[label+'atmosphere']=t.get('protocol_atmosphere')
                base[label+'figure']=t.get('figure')
                base[label+'status']=t.get('fit_status') or 'TRACE_PRESENT_REVIEW_REQUIRED'
        devices.append(base)
    # Explicitly advertise all standard protocol columns, so absence stays blank.
    for d in devices:
        for p in PROTOCOLS:
            prefix=p.replace('ISOS-','ISOS_').replace('-','_')
            d.setdefault(prefix+'_count',0)
            for suffix in ('time_h','retention_pct','T80_h','temperature_C','atmosphere','figure','status'):
                d.setdefault(prefix+'_E1_'+suffix,None)
    # Evidence-only stability panels can be associated to the same device row
    # WITHOUT implying that their numerical time series was recovered.
    # Require explicit device-category names in the source inventory; never
    # guess panel order or copy measured values to another formulation.
    inventory_inputs=list(protocol_inventory)
    for d in devices:
        source=_canon(d.get('pdf_file')).casefold()
        this_category=_token(d.get('device_category'))
        for panel in inventory_inputs:
            inv_source=_canon(panel.get('source_file')).casefold()
            # A renaming is permitted only if the supplied inventory refers
            # to one unique source; never cross-link several publications.
            def _normalized_pdf_name(n):
                return re.sub(r'(?i)\s*\(\d+\)(?=\.pdf$)','',n)
            if inv_source != source and _normalized_pdf_name(inv_source)!=_normalized_pdf_name(source):
                unique_inv={_canon(i.get('source_file')).casefold() for i in inventory_inputs}
                unique_docs={_canon(i.get('pdf_file')).casefold() for i in devices}
                if not(len(unique_inv)==1 and len(unique_docs)==1):continue
            try: names=json.loads(panel.get('source_category_labels') or '[]')
            except (TypeError,ValueError): names=[]
            if not isinstance(names,list):continue
            if this_category not in {_token(x) for x in names}:continue
            protocol=str(panel.get('protocol') or '')
            if not protocol.startswith('ISOS-'):continue
            prefix=protocol.replace('ISOS-','ISOS_').replace('-','_')
            d[prefix+'_evidence_count']=int(d.get(prefix+'_evidence_count') or 0)+1
            evidence_key=prefix+'_evidence_panels'
            d[evidence_key]=str(d.get(evidence_key) or '')+(", " if d.get(evidence_key) else '')+str(panel.get('figure') or '')+str(panel.get('panel') or '')
            d[prefix+'_evidence_status']='PROTOCOL_IDENTIFIED; NUMERICAL_TRACE_MAY_BE_MISSING'
        for protocol in PROTOCOLS:
            prefix=protocol.replace('ISOS-','ISOS_').replace('-','_')
            d.setdefault(prefix+'_evidence_count',0)
            d.setdefault(prefix+'_evidence_panels',None)
            d.setdefault(prefix+'_evidence_status',None)
    inventory=[]
    for item in inventory_inputs:
        obj=dict(item)
        obj['evidence_only_not_a_digitized_trace']=True
        inventory.append(obj)
    return devices,experiments,quarantine,inventory
