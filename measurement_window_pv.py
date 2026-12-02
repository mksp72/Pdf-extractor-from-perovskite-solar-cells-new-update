"""Publication-agnostic PCE-centred scientific-prose measurement extractor.

No publication-specific names, filenames, DOIs or numerical results occur here.
Searches nearby measurements with flexible syntax, converts units, and keeps
coherent device-scoped quartets only. Figures and tables are handled elsewhere.
"""
from __future__ import annotations
import re
import math

# Canonicalize presentation without erasing chemical/device identifiers.
def clean(s):
    t=str(s).translate(str.maketrans('₀₁₂₃₄₅₆₇₈₉⁻²','0123456789-2'))
    # PDF font encodings sometimes replace superscript minus with an
    # unprintable control byte. Repair it ONLY in physical area units.
    t=re.sub(r'(?i)(\b(?:cm|m))\s*[\x00-\x1f]\s*2\b',r'\1-2',t)
    t=t.replace('−','-').replace('–','-').replace('·',' ').replace('⋅',' ').replace('⁄','/')
    t=t.replace('㎠','cm2').replace('²','2').replace('μ','u').replace('µ','u')
    return ' '.join(t.split())

NUM=r'(?<![\d.])(?P<val>\d{1,5}(?:\.\d{1,6})?)(?!\d)'
SEP=r'(?:\s|\(|\)|:|=|of|was|is|at|reached|achieved|up\s+to|around|approximately|~|about|,){0,30}'
PCE_LABEL=r'(?:\bPCE\b|\bpower\s+conversion\s+efficienc(?:y|ies)\b)'
LABELS={
 'pce0':PCE_LABEL,
 'voc0':r'\bV\s*oc\b|\bopen[ -]?circuit\s+voltage\b',
 'jsc0':r'\bJ\s*sc\b|\bshort[ -]?circuit\s+current\s*density\b',
 'ff0':r'\bFF\b|\bfill\s*factor\b',
}
# All currents convert to mA/cm2. 1 A/m2 = 0.1 mA/cm2.
CURRENT_UNIT=r'(?:mA\s*(?:/|\s+)\s*cm\s*(?:-?2|\^-?2)|mA\s*cm\s*-2|A\s*(?:/|\s+)\s*m\s*(?:-?2|\^-?2)|A\s*m\s*-2|A\s*(?:/|\s+)\s*cm\s*(?:-?2|\^-?2)|A\s*cm\s*-2)'
UNITS={'pce0':r'%|percent','voc0':r'mV|V','jsc0':CURRENT_UNIT,'ff0':r'%|percent'}


def _unit_value(field,v,unit):
    v=float(v);u=re.sub(r'\s+','',unit).lower().replace('^','')
    if field=='voc0':return v/1000 if u=='mv' else v
    if field=='jsc0':
        if u.startswith('ma'):return v
        return v*0.1 if 'm-2' in u or '/m2' in u or 'm2' in u and 'cm' not in u else v*1000
    if field=='ff0':return v*100 if u=='' and v<=1 else v
    return v


def mentions(text):
    """Return measurements with source offsets; label may precede/follow value."""
    t=clean(text);out=[]
    for field,label in LABELS.items():
        unit=UNITS[field]
        exprs=[
          re.compile(r'(?P<label>'+label+r')(?:(?![.;]|\bPCE\b).){0,70}?'+NUM+r'\s*(?P<unit>'+unit+r')',re.I),
          re.compile(NUM+r'\s*(?P<unit>'+unit+r')(?:(?![.;]).){0,32}?(?P<label>'+label+r')',re.I),
        ]
        for expr in exprs:
            for m in expr.finditer(t):
                raw=m.group('val');unitstr=m.group('unit')
                value=_unit_value(field,raw,unitstr)
                if field=='pce0' and not(1<=value<=45):continue
                if field=='voc0' and not(.25<=value<=3):continue
                if field=='jsc0' and not(1<=value<=50):continue
                if field=='ff0' and not(1<=value<=100):continue
                out.append({'field':field,'value':value,'start':m.start('val'),'end':m.end('unit'),
                            'label_start':m.start('label'),'evidence':m.group(0)})
        # FF can be reported dimensionlessly e.g. 'FF of 0.79', not a percentage.
        if field=='ff0':
            rx=re.compile(r'(?P<label>'+label+r')\s*(?:of|=|:|was|is)?\s*'+NUM+r'(?!\s*(?:%|percent))',re.I)
            for m in rx.finditer(t):
                v=float(m.group('val'))
                if .2<=v<=.95:
                    out.append({'field':field,'value':v*100,'start':m.start('val'),'end':m.end('val'),
                                'label_start':m.start('label'),'evidence':m.group(0)})
    return sorted(out,key=lambda r:r['start'])

# Formula identifiers are recognized by shape, not by chemical names.
FORMULA=re.compile(r'\((?P<name>[A-Za-z][A-Za-z0-9+\-]{1,22})\)\s*\d+\s*\([^()]{1,30}\)\s*\d+\s*[A-Za-z][A-Za-z0-9()]{3,45}',re.I)

def _is_close(a,b):return abs(a-b)<160

def quartets(text,known_labels=(),source_file='',source_page=None):
    """Extract nearby cohesive sets; do not infer forward/reverse scan direction.

    Device names are observed from this text or supplied *at runtime* by the
    stability reader. No source-specific registry is used.
    """
    t=clean(text);ms=mentions(t)
    pces=[m for m in ms if m['field']=='pce0']
    identities=[]
    for m in FORMULA.finditer(t):identities.append((m.start(),m.end(),m.group('name'),m.group(0)))
    for label in known_labels:
        label=str(label).strip()
        if len(label)<2 or len(label)>90:continue
        for m in re.finditer(r'(?<![A-Za-z0-9])'+re.escape(label)+r'(?![A-Za-z0-9])',t,re.I):
            identities.append((m.start(),m.end(),label,m.group(0)))
    # Device identifiers can be substrings of longer, chemically distinct identifiers.
    # Never allow the shorter substring to claim a value whose source names
    # the longer compound. Preserve all nonoverlapping identity mentions.
    longest=[]
    for item in sorted(identities,key=lambda a:(-(a[1]-a[0]),a[0])):
        if any(other[0]<=item[0] and item[1]<=other[1] for other in longest):
            continue
        longest.append(item)
    identities=sorted(longest,key=lambda a:a[0])
    out=[]
    for i,p in enumerate(pces):
        # Never combine metrics from two PCE blocks in the same paragraph.
        left=max(0,p['start']-210)
        right=min(len(t),p['end']+220)
        if i: left=max(left,(pces[i-1]['end']+p['start'])//2)
        if i+1<len(pces):
            # The next PCE *label* starts a new result. A midpoint between
            # numerical PCE values can cut off the current result's Jsc/FF,
            # especially when four metrics are followed by a sentence about
            # another PCE. Keep the current quartet intact up to that label.
            next_start=pces[i+1]['label_start']
            if next_start>p['end']:
                right=min(right,next_start)
        nearby=[m for m in ms if left<=m['start']<right]
        # Require exactly one numerical measurement of each type in the window.
        # Deduplicate equivalent regex paths for the same physical token.
        fields={}
        for field in LABELS:
            choices=[m for m in nearby if m['field']==field]
            uniq={round(c['value'],6) for c in choices}
            if len(uniq)!=1:break
            fields[field]=next(iter(uniq))
        if len(fields)!=4:continue
        # A new named device between the PCE and its subsequent metrics marks
        # a different measurement clause, even if no new PCE is reported.
        farthest=max(m['end'] for m in nearby if m['field'] in fields)
        intervening=[a for a in identities if p['end']<=a[0]<farthest]
        if intervening:continue
        if abs(fields['voc0']*fields['jsc0']*fields['ff0']/100-fields['pce0'])>max(1.3,.08*fields['pce0']):continue
        # Prefer the closest preceding explicit device/formula identifier; a
        # following device identifier may be used if no preceding one exists.
        preceding=[a for a in identities if a[1]<=p['start'] and p['start']-a[1]<=165]
        following=[a for a in identities if a[0]>=p['end'] and a[0]-p['end']<=145]
        if preceding: item=max(preceding,key=lambda a:a[1])
        elif following:item=min(following,key=lambda a:a[0])
        else:continue
        if re.search(r'\b(?:certification|certified|independent testing)\b',t[item[1]:p['start']],re.I):continue
        evidence=t[max(0,item[0]-55):min(len(t),right)][:500]
        out.append({'device_label':item[2], 'chemical_formula':item[3],
                    'values':fields,'scan_direction':None,
                    'source_file':str(source_file),'source_page':source_page,
                    'method':'unit_aware_local_pce_window','source_excerpt':evidence,
                    'measurement_kind':'champion' if re.search(r'\b(?:best.performing|champion|highest)\b',t[max(0,item[0]-120):p['start']],re.I) else 'reported'})
    return out
