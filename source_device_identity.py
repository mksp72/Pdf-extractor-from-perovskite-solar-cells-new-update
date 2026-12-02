"""Publication-local, source-independent J-V/device identity reconstruction.

A source measurement is never assigned merely because its plot is on the same
page, has the highest PCE, or resembles a short chemical substring.  Valid
identity links are exact canonical labels, *explicit* source-defined aliases,
or a unique device label in the same measurement clause. Ambiguous source
records remain available as evidence and are not written into ML fields.
"""
from __future__ import annotations

import json
import hashlib
import math
import re
import unicodedata
from collections import defaultdict

PV = ('pce0', 'voc0', 'jsc0', 'ff0')
_CONTEXT = ('architecture', 'device_architecture', 'absorber_formula',
            'perovskite_type', 'etl', 'htl', 'passivation', 'passivation_agent',
            'active_area_cm2', 'device_area_cm2', 'area_cm2')
_STOP = re.compile(r'(?i)\b(?:average|median|population|box\s*plot|simulated|theoretical|certified|stabilized|steady.state)\b')
_CONDITION_SUFFIX = re.compile(r'(?i)\s+(?:MPP|MPPT|continuous\s+tracking|unencapsulated|encapsulated|stability\s+test)\s*$')


def canonical(value):
    value = unicodedata.normalize('NFKC', str(value or '')).casefold()
    value = value.replace('−', '-').replace('–', '-').replace('‐', '-')
    value = _CONDITION_SUFFIX.sub('', value.strip())
    # Preserve separators for substrings/chemical formulas: C60 and X/C60 are distinct.
    return re.sub(r'[^a-z0-9]+', '', value)


def _valid_label(label):
    if not label or len(str(label)) > 100:
        return False
    try:
        from source_label_quality import reject_reason
        from source_category_reconcile import is_non_device_label
        if reject_reason(label) or is_non_device_label(label):
            return False
    except ImportError:
        pass
    return True


def _same_context(a, b):
    for key in _CONTEXT:
        left = str(a.get(key) or '').strip().casefold()
        right = str(b.get(key) or '').strip().casefold()
        if left and right and left != right:
            return False
    return True


def _num(v):
    try:
        n = float(v)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def _consistent(values):
    p, v, j, f = (_num(values.get(k)) for k in PV)
    if None in (p, v, j, f):
        return False
    return (0 < p <= 55 and .35 < v < 5 and 1 < j < 65 and
            15 < f <= 100 and abs(v*j*f/100 - p) <= max(.9, .06*p))


def _source_aliases(pages, valid_labels):
    """Find named aliases explicitly defined in a publication, not inferred.

    Examples: 'surface-treated film (ST)' and 'A, hereafter called B'. The
    candidate must be a label already present among stability categories.
    """
    labels = {canonical(x): x for x in valid_labels}
    edges = defaultdict(set)
    definitions = []
    alias = re.compile(r'(?i)([A-Za-z][A-Za-z0-9+/@.\- ]{2,65}?)\s*'
                       r'(?:\(\s*(?:denoted\s+as|referred\s+to\s+as|hereafter|labeled|labelled)\s+'
                       r'([A-Za-z][A-Za-z0-9+/@.\-]{1,28})\s*\)'
                       r'|,\s*(?:hereafter\s+)?(?:denoted|referred\s+to|labeled|labelled)\s+as\s+'
                       r'([A-Za-z][A-Za-z0-9+/@.\-]{1,28}))')
    for _file, _page, text in pages:
        for hit in alias.finditer(text):
            long_name = hit.group(1).strip()
            short_name = (hit.group(2) or hit.group(3)).strip()
            long_key, short_key = canonical(long_name), canonical(short_name)
            if not short_key or len(short_key) < 2 or len(long_key) < 4:
                continue
            # Only define a link when one side names an existing category.
            if long_key in labels and short_key != long_key:
                edges[short_key].add(long_key)
                definitions.append((short_key, long_key, 'EXPLICIT_SOURCE_ALIAS'))
            if short_key in labels and long_key != short_key:
                edges[long_key].add(short_key)
                definitions.append((long_key, short_key, 'EXPLICIT_SOURCE_ALIAS'))
    return edges, definitions


def _mentions(text, labels):
    """Read exact category spans, rejecting embedded shorter category names."""
    hits = []
    for label in labels:
        name = str(label).strip()
        if not _valid_label(name) or len(name) < 3:
            continue
        for m in re.finditer(r'(?<![A-Za-z0-9/+@])'+re.escape(name)+
                             r'(?![A-Za-z0-9/+@])', text, re.I):
            hits.append((m.start(), m.end(), name))
    # If two distinct labels overlap, only the longer/full category is accepted.
    return [h for h in hits if not any(h is not other and
            h[0] >= other[0] and h[1] <= other[1] and
            len(other[2]) > len(h[2]) for other in hits)]


def resolve(candidate, rows, pages=()):
    """Return (row_index, reason) or (None, explicit uncertainty)."""
    valid = [(i, str(r.get('device_category') or '').strip())
             for i, r in enumerate(rows) if _valid_label(r.get('device_category'))]
    if not valid:
        return None, 'NO_VALID_DEVICE_IDENTITIES'
    by_key = defaultdict(list)
    for i, name in valid:
        by_key[canonical(name)].append(i)
    claimed = str(candidate.get('label') or '').strip()
    key = canonical(claimed)
    if key and _valid_label(claimed):
        direct = by_key.get(key, [])
        if len(direct) == 1:
            return direct[0], 'EXACT_SOURCE_DEVICE_LABEL'
        if len(direct) > 1:
            ca = _num(candidate.get('active_area_cm2'))
            if ca is not None:
                area_matches = [i for i in direct if any(_num(rows[i].get(a)) is not None and
                                abs(_num(rows[i].get(a))-ca)<0.0005
                                for a in ('active_area_cm2','device_area_cm2','area_cm2'))]
                if len(area_matches)==1:
                    return area_matches[0], 'EXACT_DEVICE_LABEL_AND_ACTIVE_AREA'
            return None, 'SAME_NAME_MULTIPLE_ROWS_NEED_CONTEXT'
        alias_edges, _ = _source_aliases(pages, (name for _, name in valid))
        aliases = {i for target in alias_edges.get(key, ()) for i in by_key.get(target, ())}
        if len(aliases) == 1:
            return next(iter(aliases)), 'EXPLICIT_SOURCE_DEFINED_ALIAS'
        if len(aliases) > 1:
            return None, 'ALIAS_MULTIPLE_TARGETS'
        return None, 'UNRECOGNIZED_CANDIDATE_LABEL'
    if key:
        return None, 'CANDIDATE_LABEL_NOT_DEVICE'
    # An unlabelled measurement may be linked only if its own short evidence
    # clause explicitly names exactly one valid device. The nearest name on
    # another page/paragraph is not evidence.
    excerpt = str(candidate.get('excerpt') or '')
    if not excerpt or _STOP.search(excerpt[:90]):
        return None, 'NO_LOCAL_DEVICE_CLAUSE'
    anchors = list(re.finditer(r'(?i)\b(?:PCE|power conversion efficiency|efficiency)\b', excerpt))
    if not anchors:
        return None, 'NO_METRIC_ANCHOR'
    mentions = _mentions(excerpt, (name for _, name in valid))
    matched = set()
    for anchor in anchors:
        left = excerpt[max(0, anchor.start()-135):anchor.start()]
        # Do not borrow the named material across a sentence boundary.
        last_boundary = list(re.finditer(r'[.;]\s+(?=[A-Z])', left))
        if last_boundary:
            left = left[last_boundary[-1].end():]
        local = _mentions(left, (name for _, name in valid))
        for _, _, named in local:
            matched.update(by_key.get(canonical(named), ()))
    if len(matched) == 1:
        return next(iter(matched)), 'UNIQUE_SAME_CLAUSE_DEVICE_LABEL'
    return None, 'AMBIGUOUS_OR_ABSENT_LOCAL_DEVICE_LABEL'


def reconcile(rows, candidates, pages=()):
    """Conservatively write a *whole* source quartet; keep full unmatched ledger.

    Never interpolate, infer aliases by edit distance, or combine partial tuples.
    Existing values survive, and the same conflicting source measurement is not
    selected by arbitrary candidate ordering.
    """
    resolved, pending = defaultdict(list), []
    for cand in candidates:
        metrics = cand.get('metrics') or {}
        if not _consistent(metrics):
            pending.append({'source':cand.get('source'), 'label':cand.get('label'),
                            'reason':'INCOMPLETE_OR_INCONSISTENT_QUARTET', 'metrics':metrics})
            continue
        idx, why = resolve(cand, rows, pages)
        if idx is None:
            pending.append({'source':cand.get('source'), 'label':cand.get('label'),
                            'reason':why, 'metrics':metrics, 'excerpt':cand.get('excerpt','')[:300]})
            continue
        row = rows[idx]
        source_area = _num(cand.get('active_area_cm2'))
        row_area = next((_num(row.get(k)) for k in ('active_area_cm2', 'device_area_cm2','area_cm2')
                        if _num(row.get(k)) is not None), None)
        if source_area is not None and row_area is not None and abs(source_area-row_area)>0.0005:
            pending.append({'source':cand.get('source'), 'label':cand.get('label'),
                            'reason':'AREA_CONFLICT', 'metrics':metrics})
            continue
        if cand.get('module') or _STOP.search(str(cand.get('kind') or '')):
            pending.append({'source':cand.get('source'),'label':cand.get('label'),
                            'reason':'NOT_CHAMPION_JV_CLASS', 'metrics':metrics})
            continue
        ca = str(cand.get('architecture') or '').lower()
        ra = str(row.get('architecture') or row.get('device_architecture') or '').lower()
        if ca and ra and ca != ra:
            pending.append({'source':cand.get('source'),'label':cand.get('label'),
                            'reason':'ARCHITECTURE_CONFLICT','metrics':metrics})
            continue
        resolved[idx].append((cand, why))
    filled = 0
    for idx, options in resolved.items():
        # Deduplicate identical tuples mentioned in abstract and results.
        signatures = defaultdict(list)
        for cand, why in options:
            signatures[tuple(round(float(cand['metrics'][k]), 3) for k in PV)].append((cand, why))
        if len(signatures) != 1:
            rows[idx]['source_identity_reconciliation_status'] = 'MULTIPLE_CONFLICTING_QUARTETS'
            pending.extend({'source':c.get('source'), 'label':c.get('label'),
                            'reason':'CONFLICTING_SAME_DEVICE_MEASUREMENTS','metrics':c.get('metrics')}
                           for c, _ in options)
            continue
        candidate, why = next(iter(signatures.values()))[0]
        metrics = candidate['metrics']
        prior = {k:_num(rows[idx].get(k)) for k in PV}
        if any(prior[k] is not None and abs(prior[k]-float(metrics[k])) >
               max(.35 if k=='pce0' else .03 if k=='voc0' else .6 if k=='jsc0' else 2.,
                   .03*float(metrics[k])) for k in PV):
            rows[idx]['source_identity_reconciliation_status'] = 'EXISTING_JV_CONFLICT'
            continue
        if not any(prior[k] is None for k in PV):
            continue
        for key in PV:
            if prior[key] is None:
                rows[idx][key] = round(float(metrics[key]), 5)
                rows[idx][key+'_source'] = str(candidate.get('source') or '')+' identity:'+why
                filled += 1
        rows[idx]['source_identity_reconciliation_status'] = 'SOURCE_DEVICE_IDENTITY_VERIFIED'
        rows[idx]['source_identity_evidence'] = why
    # A missing identity link is NOT a missing J-V measurement.  Keep each
    # independent, physically consistent quartet in a publication-wide ledger
    # even when the first row is an OCR artifact later quarantined by the
    # device-centric exporter.  Never put ambiguous values into ML pce0 etc.
    for item in pending:
        metrics = item.get('metrics') or {}
        item['candidate_id'] = hashlib.sha256(json.dumps(
            [item.get('source'), item.get('label'), metrics, item.get('reason')],
            ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()[:16]
        item['measurement_status'] = ('VALID_QUARTET_DEVICE_UNRESOLVED'
            if _consistent(metrics) else 'NOT_VALIDATED_JV_QUARTET')
    if pending and rows:
        # Record the full ledger on EVERY row.  This survives OCR-category
        # quarantine, not just when rows[0] happens to be a genuine device.
        ledger = json.dumps(pending, ensure_ascii=False, default=str)
        valid_count = sum(_consistent(item.get('metrics') or {}) for item in pending)
        for row in rows:
            row['unassigned_source_device_evidence_count'] = len(pending)
            row['publication_unassigned_jv_valid_quartets'] = valid_count
            row['publication_jv_evidence_status'] = (
                'UNMATCHED_VALID_JV_AVAILABLE_REVIEW' if valid_count
                else 'NO_VALID_UNMATCHED_QUARTET')
            # This pool is *publication-level*, not a claim that the listed
            # measurements came from this specific device category.
            row['publication_jv_candidate_ids'] = ';'.join(item['candidate_id'] for item in pending)
            row['unassigned_source_device_evidence_json'] = ledger
    return {'filled_cells':filled, 'resolved_device_rows':len(resolved),
            'unassigned_evidence':len(pending)}
