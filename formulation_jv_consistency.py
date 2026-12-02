"""Source-independent transfer of an existing complete J-V observation to the
same uniquely identified formulation across independent stability protocols.

No paper identifiers or chemistry-specific heuristics. This never synthesizes a
measurement, combines disparate scan fields, or overrides a published value.
"""
from __future__ import annotations
import math
import re
from collections import defaultdict

PV = ('pce0','voc0','jsc0','ff0')
CONTEXT = ('architecture','device_architecture','absorber_formula','perovskite_type',
           'etl','htl','electron_transport_layer','hole_transport_layer',
           'contact_type','passivation','passivation_agent',
           'active_area_cm2','device_area_cm2','area_cm2')


def _numeric(x):
    try:
        f=float(x)
        return f if math.isfinite(f) else None
    except (ValueError,TypeError):
        return None


def _canonical(s):
    from hysteresis_recovery import canonical_key
    return canonical_key(s)


def _compatible(a,b):
    for key in CONTEXT:
        av=str(a.get(key) or '').strip().casefold()
        bv=str(b.get(key) or '').strip().casefold()
        if av and bv and av!=bv:
            return False
    return True


def _source_complete(row):
    vals={k:_numeric(row.get(k)) for k in PV}
    if any(v is None for v in vals.values()):return False
    if not (0 < vals['voc0'] < 5 and 0 < vals['jsc0'] < 60
            and 5 < vals['ff0'] <= 100 and 0 < vals['pce0'] < 55):return False
    if abs(vals['voc0']*vals['jsc0']*vals['ff0']/100-vals['pce0']) > max(1.2,.09*vals['pce0']):return False
    provenance=[str(row.get(k+'_source') or '').strip() for k in PV]
    if not all(provenance):return False
    if any(re.search(r'(?i)median|box.?plot|population|statistic|inferred\s*from\s*other\s*device',p) for p in provenance):return False
    # A quartet may be graph-derived, but each field must document its source.
    # Never certify a quartet merely because a status flag is nonempty.
    return True


def propagate(rows):
    """Modify rows in place and return counts; group by publication and full category.

    Source quartet transfer is refused if donor rows offer competing numerical
    observations, incompatible device properties, or a destination has a
    conflicting measurement. All source metadata is retained.
    """
    from source_category_reconcile import is_non_device_label
    by_key=defaultdict(list)
    for row in rows:
        category=str(row.get('device_category') or '').strip()
        if not category or is_non_device_label(category):continue
        key=(str(row.get('pdf_file') or '').casefold(),_canonical(category))
        if key[0] and key[1]:by_key[key].append(row)
    stats={'filled_cells':0,'filled_rows':0,'ambiguous_rows':0,'skipped_nondevice_rows':0}
    for group in by_key.values():
        donors=[r for r in group if _source_complete(r)]
        if not donors:continue
        for dest in group:
            if _source_complete(dest):continue
            # A complete different quartet in the destination is not missing.
            if all(_numeric(dest.get(k)) is not None for k in PV):continue
            matching=[src for src in donors if src is not dest and _compatible(src,dest)]
            signatures={tuple(round(_numeric(src[k]),5) for k in PV) for src in matching}
            if len(signatures)!=1:
                if len(signatures)>1:
                    dest['same_formulation_jv_status']='CONFLICTING_VALID_SOURCE_QUARTETS'
                    stats['ambiguous_rows']+=1
                continue
            donor=matching[0]
            # Even one prior contradictory source value blocks whole-quartet transfer.
            if any(_numeric(dest.get(k)) is not None and
                   abs(_numeric(dest[k])-_numeric(donor[k]))>
                   max(.6 if k=='pce0' else .04 if k=='voc0' else 1.0 if k=='jsc0' else 4.,
                       .05*abs(_numeric(donor[k]))) for k in PV):
                dest['same_formulation_jv_status']='CONFLICT_DESTINATION_SOURCE_VALUES'
                stats['ambiguous_rows']+=1
                continue
            added=0
            for k in PV:
                if _numeric(dest.get(k)) is None:
                    dest[k]=_numeric(donor[k])
                    dest[k+'_source']=str(donor[k+'_source'])+'; SAME_FORMULATION_MEASUREMENT_NOT_SAME_CELL'
                    added+=1
            if added:
                dest['same_formulation_jv_status']='UNIQUE_SOURCE_QUARTET_SHARED_ACROSS_STABILITY_PROTOCOLS'
                dest['same_formulation_jv_review_required']=True
                stats['filled_cells']+=added
                stats['filled_rows']+=1
    return stats
