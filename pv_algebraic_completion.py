"""Source-constrained one-missing photovoltaic quartet completion (1-sun, 100 mW/cm²).

Never repairs more than one missing component; never overwrites measurements;
never treats an algebraic estimate as a published Voc. All values must belong to
one source-matched row and share a source measurement set.
"""
import math
FIELDS=('pce0','voc0','jsc0','ff0')
BOUNDS={'pce0':(0.2,40),'voc0':(0.3,5),'jsc0':(0.2,60),'ff0':(25,98)}
def _num(v):
    try:
        f=float(v)
        return f if math.isfinite(f) else None
    except (ValueError,TypeError):return None

def complete(rows):
    repairs=[]
    for row in rows:
        missing=[k for k in FIELDS if _num(row.get(k)) is None]
        if len(missing)!=1:continue
        field=missing[0]
        if not all(_num(row.get(k)) is not None for k in FIELDS if k!=field):continue
        # Provenance must show a coherent same-row measurement, not independent
        # ensemble medians or numbers drawn from different experiments/pages.
        sources=[str(row.get(k+'_source') or '').strip() for k in FIELDS if k!=field]
        if not all(sources) or len(set(sources))!=1:continue
        source=sources[0]
        if any(word in source.casefold() for word in ('simulation','median','boxplot','steady-state','certified')):continue
        p=_num(row.get('pce0'));v=_num(row.get('voc0'));j=_num(row.get('jsc0'));f=_num(row.get('ff0'))
        try:
            estimated={'voc0':lambda:100*p/(j*f),'jsc0':lambda:100*p/(v*f),
                       'ff0':lambda:100*p/(v*j),'pce0':lambda:v*j*f/100}[field]()
        except (ZeroDivisionError,OverflowError):continue
        lo,hi=BOUNDS[field]
        if not (lo<=estimated<=hi):continue
        row[field]=round(estimated,6)
        row[field+'_source']='ALGEBRAIC_DERIVATION_FROM_SAME_SOURCE_QUARTET; '+source
        row[field+'_derivation_status']='DERIVED_NOT_DIRECTLY_MEASURED_VERIFY_IDENTICAL_SCAN'
        repairs.append({'pdf_file':row.get('pdf_file'),'device_category':row.get('device_category'),
                        'derived_field':field,'derived_value':round(estimated,6),'basis':source})
    return repairs
