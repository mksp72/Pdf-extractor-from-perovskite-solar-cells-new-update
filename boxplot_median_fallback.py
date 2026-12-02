"""Conservative source-only boxplot medians for missing PV fields.

A boxplot median represents the population median, NOT a champion J-V measurement.
Return candidates, never replace a complete J-V record. No publication names,
figure numbers, coordinates or values are baked into the extractor.
"""
from __future__ import annotations
import re
import cv2,numpy as np
from stability_first_figure import _hsv_mask,_ocr,_image,_num
from collections import defaultdict
from pv_identity_last_pass import alias, classify


def axes_boxes(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    dark=cv2.threshold(gray,105,255,cv2.THRESH_BINARY_INV)[1]
    contours,_=cv2.findContours(dark,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    found=[]
    H,W=gray.shape
    for cnt in contours:
        x,y,w,h=cv2.boundingRect(cnt)
        if not(.022*W<w<.80*W and .075*H<h<.68*H):continue
        if w<40 or h<65:continue
        if abs(cv2.contourArea(cnt)-w*h)>w*h*.95:continue
        if any(abs(x-a[0])<9 and abs(y-a[1])<9 for a in found):continue
        found.append((x,y,w,h))
    return sorted(found,key=lambda v:(v[1],v[0]))

def _metric_from_nearby_labels(words, box):
    """Determine plotted quantity from labels adjacent to this panel, not other panels.

    OCR may read a vertically rotated quantity poorly. In that case, numeric-axis
    heuristics are allowed only where the scale is uniquely discriminating.
    """
    x,y,w,h=box
    evidence=[]
    for q in words:
        cx=q['x']+q['w']/2; cy=q['y']+q['h']/2
        if not (x-95<cx<x+w+22 and y-45<cy<y+h+24):continue
        t=re.sub(r'[^a-z0-9]+','',q['t'].lower())
        if t in ('pce','efficiency','powerconversionefficiency'):metric='pce0'
        elif t in ('voc','v0c','opencircuitvoltage'):metric='voc0'
        elif t in ('jsc','j5c','shortcircuitcurrent','currentdensity'):metric='jsc0'
        elif t in ('ff','fillfactor'):metric='ff0'
        else:continue
        # Ignore axis words separated from the panel by substantial distance.
        d=min(abs(cx-x),abs(cx-(x+w)),abs(cy-y),abs(cy-(y+h)))
        evidence.append((d,metric))
    # OCR frequently splits vertical axis titles into two tokens (V + oc,
    # J + sc, Fill + Factor). Join spatially adjacent fragments instead of
    # inferring a physical metric from the y-axis numerical scale alone.
    nearby=[]
    for q in words:
        cx=q['x']+q['w']/2;cy=q['y']+q['h']/2
        if x-105<cx<x+w+25 and y-50<cy<y+h+25:
            nearby.append((cy,cx,re.sub(r'[^a-z0-9]','',str(q['t']).lower())))
    for cy,cx,txt in nearby:
        if txt not in ('v','j','fill','open','short','power'):continue
        for yy,xx,other in nearby:
            if other==txt or abs(yy-cy)>40 or abs(xx-cx)>55:continue
            joined=txt+other
            if joined in ('voc','v0c','opencircuit','shortcircuit'):
                evidence.append((0,'voc0' if joined in ('voc','v0c','opencircuit') else 'jsc0'))
            elif joined in ('jsc','j5c','currentdensity'):
                evidence.append((0,'jsc0'))
            elif joined=='fillfactor':evidence.append((0,'ff0'))
    evidence.sort()
    return evidence[0][1] if evidence else None


def _axis_scale(words,x,y,w,h):
    ticks=[]
    for q in words:
        cx=q['x']+q['w']/2;cy=q['y']+q['h']/2
        if not (x-max(65,.6*w)<cx<x-3 and y-12<cy<y+h+12):continue
        v=_num(q['t'])
        if v is not None and 0<=v<=110:ticks.append((cy,v,cx))
    if len(ticks)<2:return None
    best=None
    from itertools import combinations
    for (ya,va,xa),(yb,vb,xb) in combinations(ticks,2):
        if abs(ya-yb)<min(24,.12*h) or va==vb or abs(xa-xb)>max(24,.15*w):continue
        m=(vb-va)/(yb-ya);b=va-m*ya
        if not (-2<m<-.0001):continue
        valid=[(yy,v,xx) for yy,v,xx in ticks if abs(xx-xa)<max(25,.17*w) and abs(m*yy+b-v)<max(.07,.02*max(abs(v),1))]
        if len(valid)<2:continue
        # Favor repeated coherent tick labels, then the physical span.
        score=(len(valid),max(q[0] for q in valid)-min(q[0] for q in valid))
        if best is None or score>best[0]:best=(score,m,b,valid)
    if best is None:return None
    _,m,b,fit=best
    values=[v for _,v,_ in fit]
    top=m*y+b;bottom=m*(y+h)+b
    if bottom<-.3 or top>120:return None
    explicit=_metric_from_nearby_labels(words,(x,y,w,h))
    metric=explicit
    if metric is None and w>.38*max((q['x']+q['w'] for q in words),default=w):
        return None  # Wide unlabeled aging/EQE panel, not a statistical PV box.
    if metric is None:
        # Values in mV or current densities are not automatically Voc/PCE.
        # Conservative fallback only for axes that have distinctive ranges.
        if 65<=top<=105 and 45<=bottom<100:metric='ff0'
        elif .4<=top<=2.6 and 0<=bottom<=2:metric='voc0'
        elif 3<top<=42 and 0<=bottom<top:
            metric='jsc0' if (top-bottom<3 and any(abs(v-round(v))>.05 for v in values)) else 'pce0'
        else:metric='unresolved'
    return dict(m=m,b=b,metric=metric,ticks=values,source='OCR_AXIS_LABEL' if explicit else 'NUMERIC_AXIS_HEURISTIC_REVIEW')

def _median_for_color(rgb,box,color):
    """Estimate the median stroke, not the whiskers, outliers or box midpoint.

    Horizontal color occupancy is measured inside the most plausible compact
    interquartile region. With no identifiable stroke, return the population-box
    center as a lower-confidence estimate, never a fabricated exact median.
    """
    x,y,w,h=box
    mask=_hsv_mask(rgb,color)
    if mask is None:return None
    roi=mask[y+3:y+h-4,x+3:x+w-4].astype(np.uint8)
    if roi.size==0:return None
    H,W=roi.shape
    col=roi.sum(axis=0).astype(float)
    # Contiguous sample groups and whisker centerlines occupy different widths.
    active=col>=max(2.0,np.quantile(col,.77)*.38)
    idx=np.where(active)[0]
    if not len(idx):return None
    chunks=np.split(idx,np.where(np.diff(idx)>2)[0]+1)
    groups=[z for z in chunks if len(z)>=max(5,int(.045*W)) and z[-1]-z[0] < .44*W]
    if not groups:return None
    results=[]
    for g in groups:
        l=max(0,int(g[0])); r=min(W,int(g[-1])+1)
        if r-l<5:continue
        band=roi[:,l:r]
        rowcounts=band.sum(axis=1).astype(float)
        peak=float(rowcounts.max())
        if peak<max(3,.22*(r-l)):continue
        # Multi-row strong connected strips localize the box (Q1..Q3).
        occupied=np.where(rowcounts>=max(3,.28*peak))[0]
        if len(occupied)<4:continue
        yparts=np.split(occupied,np.where(np.diff(occupied)>2)[0]+1)
        yparts=[z for z in yparts if 4<=z[-1]-z[0]<=.35*H]
        if not yparts:continue
        segment=max(yparts,key=lambda z:float(rowcounts[z].sum()))
        lo=int(segment[0]); hi=int(segment[-1])
        if hi-lo<4:continue
        inner=rowcounts[lo+1:hi]
        if len(inner)==0:continue
        # Median is an internal horizontal stroke longer than nearby scatter.
        yline=lo+1+int(np.argmax(inner))
        baseline=float(np.median(inner))
        extra=float(inner.max()-baseline)
        median_verified=(extra>=max(2,.17*(r-l)) and inner.max()>=.57*(r-l) and lo+2<=yline<=hi-2)
        center=(yline if median_verified else (lo+hi)/2)+y+3
        score=float(rowcounts[lo:hi+1].sum())*(1.25 if median_verified else 1)
        results.append((score,center,'MEDIAN_STROKE' if median_verified else 'IQR_MIDPOINT_PROXY'))
    if not results:return None
    return max(results,key=lambda z:z[0])[1:]

def candidates_from_rgb(rgb,legend_names=None,words=None):
    legend_names=legend_names or {}
    if words is None:words=_ocr(rgb)
    results=[]
    for box in axes_boxes(rgb):
        axis=_axis_scale(words,*box)
        if axis is None or axis['metric']=='unresolved':continue
        for color,name in legend_names.items():
            median=_median_for_color(rgb,box,color)
            if median is None:continue
            y,median_method=median
            val=axis['m']*y+axis['b']
            if not np.isfinite(val):continue
            if axis['metric']=='ff0' and not 10<val<100:continue
            if axis['metric']=='voc0' and not .4<val<2.7:continue
            if axis['metric'] in ('pce0','jsc0') and not 1<val<45:continue
            results.append(dict(device_label=name,metric=axis['metric'],value=round(float(val),4),
                color=color,source='BOX_MEDIAN_AXIS_CALIBRATED_NEEDS_VISUAL_QC',
                plot_bbox=box,median_y=round(float(y),2),median_method=median_method,
                axis_calibration_source=axis['source'],axis_tick_values=axis['ticks']))
    # Require >=2 independently labeled device boxes for numerical-only axes;
    # a solitary colored aging curve is not a photovoltaic box plot.
    by_panel=defaultdict(list)
    for r in results:by_panel[tuple(r['plot_bbox'])].append(r)
    return [r for r in results if len({z['device_label'] for z in by_panel[tuple(r['plot_bbox'])]})>=2
            or r['axis_calibration_source']=='OCR_AXIS_LABEL']

def recover(rows,main_pdf,supplements=(),max_pages=None):
    """Find box medians for missing metrics; write to ML fields only if all
    four J-V fields are absent. For partially measured J-V sets, export the
    candidate evidence but never combine different measurement populations.

    These are statistical box-plot medians, not backward J-V records. Always
    label the measurement population and retain visual QC and source page.
    """
    import fitz,json
    from pathlib import Path
    from stability_first_figure import _axis_groups,_yaxis,_legend_names
    if not rows:return 0
    missing={r.get('device_category') for r in rows if any(r.get(k) in (None,'') for k in ('pce0','voc0','jsc0','ff0'))}
    if not missing:return 0
    records=[]
    source_color_map={}
    for r in rows:
        label=r.get('pv_matching_alias') or r.get('device_category')
        if not label or classify(label)!='POTENTIAL_DEVICE':continue
        c=r.get('stability_legend_color')
        if not c:
            try:
                series=json.loads(r.get('stability_data_json') or '[]')
                colors={z.get('source_device_color') for z in series if z.get('source_device_color')}
                if len(colors)==1:c=next(iter(colors))
            except (ValueError,TypeError):pass
        if c in ('red','blue','purple','orange','green'):
            if c in source_color_map and source_color_map[c]!=label:
                source_color_map.pop(c,None)
            else:source_color_map[c]=label
    for path in (main_pdf,*supplements):
        if Path(path).suffix.lower()!='.pdf':continue
        try:
            with fitz.open(path) as doc:
                pages=[i for i,p in enumerate(doc) if (p.get_images() or len(p.get_drawings())>35)
                  and (len(p.get_text())<250 or re.search(r'(?i)\bFig\.?\s*\d+|box\s*plot|statistics|photovoltaic',p.get_text()))]
                for pi in pages if max_pages is None else pages[:max_pages]:
                    rgb=_image(doc[pi],scale=1.25)
                    ws=_ocr(rgb)
                    same_page_map={}
                    for ax in _axis_groups(ws,rgb.shape[1],rgb.shape[0]):
                        ya=_yaxis(ws,ax)
                        if not ya:continue
                        ax.update(ya)
                        m=_legend_names(ws,ax,rgb)
                        if len(m)>=2:same_page_map.update(m)
                    # Use stable color identity if available; standalone PV
                    # panels do not need to duplicate the stability legend.
                    same_page_map={**same_page_map,**source_color_map}
                    if not same_page_map:continue
                    for c in candidates_from_rgb(rgb,same_page_map,words=ws):
                        c['source_file']=Path(path).name;c['source_page']=pi+1
                        records.append(c)
        except Exception as e:
            # Preserve diagnostic evidence instead of silently swallowing all
            # failures, but never poison measured stability traces.
            for row in rows:
                if row.get('device_category') not in missing:continue
                row['boxplot_reader_error']=f'{Path(path).name}: {type(e).__name__}: {e}'
    from hysteresis_recovery import canonical_key
    count=0
    for row in rows:
        if row.get('device_category') not in missing or classify(row.get('device_category'))!='POTENTIAL_DEVICE':
            continue
        # A partly populated measured J-V quartet is never mixed with a
        # box-plot population median. Store available graphical candidates
        # separately for QC without modifying the measured quartet.
        has_measured_values=any(row.get(k) not in (None,'') for k in ('pce0','voc0','jsc0','ff0'))
        match=[c for c in records if canonical_key(alias(c['device_label']))==canonical_key(row.get('pv_matching_alias') or alias(row.get('device_category','')))]
        if not match:continue
        row['source_boxplot_median_candidates_json']=json.dumps(match,ensure_ascii=False)
        byfield=defaultdict(list)
        for c in match:byfield[c['metric']].append(c)
        for k,cands in byfield.items():
            if k not in ('pce0','voc0','jsc0','ff0') or row.get(k) is not None:continue
            if has_measured_values:
                row['boxplot_candidate_only_status']='POTENTIAL_MEDIANS_NOT_MIXED_WITH_MEASURED_JV'
                row['boxplot_candidate_available_fields']=','.join(sorted(byfield))
                continue
            # Same figure/page/repeated rendering of the same value should not
            # create an artificial ambiguity. Conflicting measurements should.
            by_source=defaultdict(list)
            for c in cands:by_source[(c['source_file'],c['source_page'])].append(c)
            usable=[]
            for key,cs in by_source.items():
                vals=np.array([x['value'] for x in cs],dtype=float)
                if len(vals)>1 and (np.max(vals)-np.min(vals))>max(.035,.012*np.median(vals)):
                    continue
                best=max(cs,key=lambda z:(z['median_method']=='MEDIAN_STROKE',
                    z['axis_calibration_source']=='OCR_AXIS_LABEL'))
                usable.append(best)
            if len(usable)!=1:
                row['boxplot_ambiguous_fields']=','.join(sorted(set(filter(None,(row.get('boxplot_ambiguous_fields','')+','+k).split(',')))))
                continue
            c=usable[0]
            row[k]=c['value']
            row[k+'_source']=f"BOXPLOT_{c['median_method']}_NOT_CHAMPION {c['source_file']} p.{c['source_page']} REVIEW_REQUIRED"
            row['pv_measurement_mixed_statistics_warning']='BOXPLOT_MEDIAN_MAY_NOT_DESCRIBE_SAME_INDIVIDUAL_DEVICE_AS_CHAMPION_JV'
            count+=1
    return count
