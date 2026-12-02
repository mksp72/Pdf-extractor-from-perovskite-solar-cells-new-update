"""Adaptive physics-based J-V plot recovery (experimental, v18.7.5.10).

Drop-in replacement for the older raster_jv_measurement_recovery.py.
No device-specific voltage/current/FF gates. Reads rendered vector and raster PDF
pages. Graph digitization is a *candidate* unless scan/legend identity and solar
irradiance are securely known. Writes JSONL audit for every attempted figure.

Scope: linear axes and colored traces. Log/symlog axes, black/dashed traces,
non-locally labelled legends, overlapping curves, unresolved active area and
scans require review. Does not fabricate forward/reverse pairs or HI.
"""
from __future__ import annotations
from pathlib import Path
from itertools import combinations
import json, re, math, os
import fitz, cv2, numpy as np
from general_curve_reader import ocr_page_words, _mask

COLOR_CLASSES = ('red','violet','magenta','blue','cyan','green','orange')
NUMBER = re.compile(r'^[-+−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?$')
VOLTAGE_LABEL = re.compile(r'^(?:voltage|potential|bias|V\s*\(?V\)?)$',re.I)
CURRENT_LABEL = re.compile(r'current|density|mA\s*[/ ]\s*cm|mA\s*cm',re.I)

def _key(s): return re.sub(r'[^a-z0-9]','',str(s).lower())

def _number(text):
    s=str(text).strip().replace('−','-').replace('–','-').replace(',','').strip('()[]{}:;%')
    if not NUMBER.fullmatch(s): return None
    try:
        x=float(s)
        return x if math.isfinite(x) else None
    except ValueError: return None

def _unique_words(words):
    out=[]; seen=set()
    for w in words:
        if len(w)<5:continue
        k=(round(w[0],1),round(w[1],1),_key(w[4]))
        if k not in seen:out.append(w);seen.add(k)
    return out

def _axis_fit(points, horizontal=True):
    """Robust line fit to 3+ consistent numerical ticks, without ranges.

    Generate candidate lines from tick pairs, score each by relative residual
    against the actual tick span and number of corroborating ticks.
    """
    if len(points)<3:return None
    axis=0 if horizontal else 1
    p=np.asarray([[float(z[axis]),float(z[2])] for z in points],float)
    if len(p)>90: # avoid quadratic explosion from unrelated OCR numbers
        return None
    results=[]
    for i,j in combinations(range(len(p)),2):
        delta=p[j,0]-p[i,0]
        if abs(delta)<5 or abs(p[j,1]-p[i,1])<1e-10:continue
        slope=(p[j,1]-p[i,1])/delta
        if abs(slope)<1e-9:continue
        inter=p[i,1]-slope*p[i,0]
        span=max(1e-10, float(np.ptp(p[:,1])))
        tol=max(0.012*span,abs(slope)*2.5)
        inliers=np.abs(p[:,1]-slope*p[:,0]-inter)<=tol
        if inliers.sum()<3:continue
        q=p[inliers]
        if np.ptp(q[:,0])<15 or len(np.unique(np.round(q[:,1],8)))<3:continue
        a,b=np.polyfit(q[:,0],q[:,1],1)
        residual=np.abs(q[:,1]-(a*q[:,0]+b))
        qspan=np.ptp(q[:,1])
        if qspan<=0 or np.median(residual)>max(qspan*.025, abs(a)*2.):continue
        # A true plotting axis should have monotonic values and a substantial span.
        score=(len(q),float(np.ptp(q[:,0])),float(-np.median(residual)))
        results.append((score,{'slope':float(a),'intercept':float(b),
              'ticks':[points[n] for n in np.where(inliers)[0]],
              'error':float(np.median(residual))}))
    return max(results,key=lambda t:t[0])[1] if results else None

def _group_coordinate(points,dim,tolerance):
    groups=[]
    for p in sorted(points,key=lambda x:x[dim]):
        for g in groups:
            if abs(p[dim]-float(np.median([q[dim] for q in g])))<=tolerance:
                g.append(p);break
        else: groups.append([p])
    return groups

def _candidate_axes(words,page_width,page_height):
    """Detect independently calibrated plot panels from OCR tick rows/columns.

    No fixed cell voltage, current density, chart size or y origin assumptions.
    The remaining safeguards concern geometric consistency, not PV performance.
    """
    nums=[]
    for w in words:
        n=_number(w[4]);
        if n is not None:
            nums.append((.5*(w[0]+w[2]),.5*(w[1]+w[3]),n,str(w[4])))
    labels=[w for w in words if VOLTAGE_LABEL.fullmatch(str(w[4]).strip(' ():'))]
    candidates=[]
    for label in labels:
        lx=.5*(label[0]+label[2]); ly=.5*(label[1]+label[3])
        # Search is proportional to the PDF page dimensions; group numeric rows.
        nearby=[q for q in nums if abs(q[0]-lx)<.48*page_width
                and 0<ly-q[1]<.14*page_height]
        for group in _group_coordinate(nearby,1,max(3.,.009*page_height)):
            group=sorted(group,key=lambda v:v[0]);
            # Split adjacent panels where tick values restart or an unusually
            # large horizontal gap separates numerical tick clusters.
            segments=[];segment=[]
            gaps=np.diff([p[0] for p in group]); typical=np.median(gaps[gaps>2]) if np.any(gaps>2) else 0
            for i,p in enumerate(group):
                restart=bool(segment and p[2]<segment[-1][2] and len(segment)>=3)
                gap=bool(segment and typical>0 and p[0]-segment[-1][0]>max(3.0*typical,.16*page_width))
                if restart or gap:segments.append(segment);segment=[]
                segment.append(p)
            if segment:segments.append(segment)
            for seg in segments:
                xf=_axis_fit(seg,True)
                if not xf:continue
                ticks=xf['ticks']; xs=[p[0] for p in ticks]
                xleft,xright=min(xs),max(xs)
                if xright-xleft<.035*page_width:continue
                baseline=float(np.median([p[1] for p in ticks]))
                # Find numeric tick columns immediately left or right of plot.
                for side in (-1,1):
                    y_candidates=[q for q in nums if
                        (xleft-.13*page_width<q[0]<xleft-1 if side<0 else xright+1<q[0]<xright+.13*page_width)
                        and .07*page_height<baseline-q[1]<.8*page_height]
                    for yg in _group_coordinate(y_candidates,0,max(3.,.009*page_width)):
                        yf=_axis_fit(yg,False)
                        if not yf:continue
                        yt=yf['ticks']; ys=[p[1] for p in yt]
                        top=min(ys); bottom=max(ys)
                        if bottom-top<.035*page_height:continue
                        # Estimate plot footprint from tick outer limits and
                        # small proportional edge margin; do not assume y=0 at bottom.
                        dx=max(2.,.035*(xright-xleft));dy=max(2.,.045*(bottom-top))
                        rect=(max(0.,xleft-dx),max(0.,top-dy),
                              min(page_width,xright+dx),min(page_height,baseline+dy))
                        if rect[2]-rect[0]<10 or rect[3]-rect[1]<10:continue
                        candidates.append(dict(x_slope=xf['slope'],x_intercept=xf['intercept'],
                            y_slope=yf['slope'],y_intercept=yf['intercept'],
                            xmin=rect[0],ytop=rect[1],xmax=rect[2],ybottom=rect[3],
                            x_ticks=ticks,y_ticks=yt,tick_error_x=xf['error'],
                            tick_error_y=yf['error'],panel_side=side))
    unique=[]
    for a in sorted(candidates,key=lambda x:(-len(x['x_ticks'])-len(x['y_ticks']),x['xmin'])):
        if not any(abs(a['xmin']-b['xmin'])<.015*page_width and
                   abs(a['ybottom']-b['ybottom'])<.015*page_height for b in unique):unique.append(a)
    return unique

def _trace_color(hsv,ax,color,zoom):
    """Recover a connected trace over its complete voltage range.

    Column observations are restricted to image components spanning a
    meaningful fraction of a plot. Avoid median of unrelated legend pixels.
    """
    rect=ax['xmin'],ax['ytop'],ax['xmax'],ax['ybottom']
    x0=max(0,int(rect[0]*zoom));x1=min(hsv.shape[1],int(rect[2]*zoom))
    y0=max(0,int(rect[1]*zoom));y1=min(hsv.shape[0],int(rect[3]*zoom))
    if x1-x0<25 or y1-y0<20:return None,'SMALL_RENDERED_PANEL'
    mask=_mask(hsv[y0:y1,x0:x1],color)
    if mask.dtype!=np.uint8:mask=mask.astype(np.uint8)
    mask=(mask>0).astype(np.uint8)
    # Axis/grid clutter is typically gray and already excluded by color mask.
    # Connect tiny antialiasing gaps, but do not bridge separated curves.
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    minimum_span=.26*(x1-x0)
    ids=[i for i in range(1,count) if stats[i,cv2.CC_STAT_WIDTH]>=minimum_span
         and stats[i,cv2.CC_STAT_AREA]>=max(12,.0003*(x1-x0)*(y1-y0))]
    if not ids:return None,'NO_CONNECTED_COLOR_TRACE'
    ids.sort(key=lambda i:stats[i,cv2.CC_STAT_WIDTH],reverse=True)
    if len(ids)>1 and stats[ids[1],cv2.CC_STAT_WIDTH]>.8*stats[ids[0],cv2.CC_STAT_WIDTH]:
        return None,'AMBIGUOUS_MULTIPLE_SAME_COLOR_TRACES'
    comp=(labels==ids[0])
    xx=[];yy=[]
    for x in range(comp.shape[1]):
        ys=np.flatnonzero(comp[:,x])
        if len(ys):xx.append(x);yy.append(float(np.median(ys)))
    if len(xx)<20 or np.ptp(xx)<minimum_span:return None,'INSUFFICIENT_TRACE_COVERAGE'
    volt=(np.asarray(xx,float)+x0)/zoom*ax['x_slope']+ax['x_intercept']
    curr=(np.asarray(yy,float)+y0)/zoom*ax['y_slope']+ax['y_intercept']
    order=np.argsort(volt);volt=volt[order];curr=curr[order]
    return (volt,curr),'TRACE_FOUND'

def _intercept(x,y,target):
    """Find measured interpolated crossing; no extrapolation."""
    z=y-target
    candidates=[]
    for i in range(len(x)-1):
        if z[i]==0:candidates.append(float(x[i]))
        elif z[i]*z[i+1]<0:
            candidates.append(float(x[i]+(x[i+1]-x[i])*(-z[i])/(z[i+1]-z[i])))
    if len(x) and z[-1]==0:candidates.append(float(x[-1]))
    return candidates

def _physics(volt,current,irradiance_mw_cm2=None):
    """Digitized *signed* trace -> physics.  Irradiance optional.

    Uses only measured interpolated zero crossings. Maximum generated power
    is max(0,-V*J) for the standard electrical sign convention, or max(0,V*J)
    for a displayed positive photocurrent, with polarity selected by Jsc.
    Only power between 0 and Voc is considered. No fitted/theoretical PCE.
    """
    if len(volt)<20:return None,'SHORT_TRACE'
    j0=_intercept(current,volt,0.)
    if not j0:
        # OCR tick glyph centers may be offset a few pixels from axis ticks;
        # permit small *explicitly flagged* endpoint interpolation/extrapolation
        # only within 2% of the calibrated voltage span.
        edge=min(range(len(volt)),key=lambda i:abs(volt[i]))
        span=float(np.ptp(volt))
        if abs(volt[edge])>.02*span or edge not in (0,len(volt)-1):
            return None,'JSC_ZERO_VOLTAGE_NOT_COVERED'
        near=(0,1) if edge==0 else (len(volt)-2,len(volt)-1)
        a,b=near
        if abs(volt[b]-volt[a])<1e-12:return None,'JSC_EXTRAPOLATION_UNSTABLE'
        j0=[float(current[a]+(0-volt[a])*(current[b]-current[a])/(volt[b]-volt[a]))]
        jsc_endpoint_extrapolated=True
    else:jsc_endpoint_extrapolated=False
    jsc=float(np.median(j0))
    v0=_intercept(volt,current,0.)
    if not v0:return None,'VOC_ZERO_CURRENT_NOT_COVERED'
    # Select a physically directed crossing with opposite terminal sign.
    eligible=[v for v in v0 if abs(v)>1e-9]
    if not eligible:return None,'VOC_ZERO_CROSSING_AMBIGUOUS'
    voc=min(eligible,key=lambda v:abs(v))
    inside=(volt>=min(0.,voc))&(volt<=max(0.,voc))
    if inside.sum()<8:return None,'MPP_REGION_INSUFFICIENT_POINTS'
    v=np.r_[0.,volt[inside],voc];j=np.r_[jsc,current[inside],0.]
    # Choose electrical sign from observed short-circuit current and voltage.
    power=np.maximum(0., v*j*np.sign(voc*jsc))
    pmax=float(np.max(power))
    denom=abs(voc*jsc)
    if denom==0:return None,'ZERO_DENOMINATOR'
    ff=100*pmax/denom
    # Broad 30-98% FF is a *review* envelope, not a suppression gate.
    # Do not discard measured trace physics just because a cell is poor or unusual.
    if not(0.0<ff<=100.5):return None,'NONPHYSICAL_FILL_FACTOR'
    result={'voc0':round(voc,6),'jsc0':round(abs(jsc),6),
            'jv_graph_jsc_signed_mA_cm2':round(jsc,6),
            'jv_graph_current_sign':('negative' if jsc<0 else 'positive'),
            'jv_graph_ff_review_range':'WITHIN_30_98' if 30<=ff<=98 else 'OUTSIDE_30_98_REVIEW',
            'jv_graph_voc_review_range':'WITHIN_0_5_V' if 0<=voc<=5 else 'OUTSIDE_0_5_V_REVIEW',
            'jv_graph_jsc_review_range':'WITHIN_ABS_0_60' if 0<=abs(jsc)<=60 else 'OUTSIDE_ABS_0_60_REVIEW',
            'ff0':round(ff,4),'jv_graph_pmax_mw_cm2':round(pmax,6),
            'jv_graph_n_points':len(volt),'jv_graph_jsc_small_extrapolation':jsc_endpoint_extrapolated,'jv_graph_power_sign':int(np.sign(voc*jsc))}
    if irradiance_mw_cm2 is not None and float(irradiance_mw_cm2)>0:
        result['pce0']=round(100*pmax/float(irradiance_mw_cm2),6)
        result['jv_graph_irradiance_mw_cm2']=float(irradiance_mw_cm2)
    return result,'PHYSICS_ESTIMATED'

def _legend_color(words,hsv,ax,name,zoom):
    """Conservative category-to-color link using legend swatch by label.

    Never infer a device identity from a plotted trace color alone.
    """
    target=_key(name)
    if len(target)<3:return None
    candidates=[]
    for w in words:
        if _key(w[4])!=target:continue
        x0,y0,x1,y1=map(float,w[:4]);midy=.5*(y0+y1)
        if not(ax['xmin']<=x0<=ax['xmax'] and ax['ytop']<=midy<=ax['ybottom']):continue
        # Swatches are normally just left of labels, not inside the glyphs.
        for side in (-1,1):
            a=x0-.09*(ax['xmax']-ax['xmin']) if side<0 else x1+2
            b=x0-2 if side<0 else x1+.09*(ax['xmax']-ax['xmin'])
            pa,pb=int(max(0,a*zoom)),int(min(hsv.shape[1],b*zoom))
            ya,yb=int(max(0,(midy-3)*zoom)),int(min(hsv.shape[0],(midy+3)*zoom))
            if pb<=pa or yb<=ya:continue
            roi=hsv[ya:yb,pa:pb];scores=sorted(
                [(int((_mask(roi,c)>0).sum()),c) for c in COLOR_CLASSES],reverse=True)
            if scores and scores[0][0]>=max(6,roi.shape[0]*2) and (
                    len(scores)==1 or scores[0][0]>=1.5*scores[1][0]):
                candidates.append(scores[0][1])
    return candidates[0] if candidates and len(set(candidates))==1 else None

# Common solar-simulator terminology and incident-power units.
_SUN_WORDS = re.compile(r"(?i)(?:\b(?:one|1(?:\.0+)?)\s*[- ]?sun\b|\bsimulat(?:ed|ion|or)\s*(?:of\s*)?(?:one|1(?:\.0+)?)\s*[- ]?sun\b|\b(?:AM\s*1\.?5\s*G|AM1\.?5G)\b)")
_POWER_NUM = re.compile(r"(?i)(?<![\w.])(\d+(?:\.\d+)?)\s*(mW\s*(?:/\s*cm\s*(?:\^\s*[-−]?2|[-−]?2|²)|\.?\s*cm\s*(?:[-−]2|²))|W\s*/\s*m\s*(?:\^\s*2|2|²)|kW\s*/\s*m\s*(?:\^\s*2|2|²))")

def _irradiance(row,source_text=''):
    """Return (mW/cm², provenance), with explicit values overriding assumptions.

    Missing irradiance is assumed 1 sun / 100 mW/cm² BY USER POLICY,
    never silently presented as experimentally established.  AM1.5G alone
    identifies a spectral condition, not an irradiance measurement; it therefore
    leads to the assumed-value provenance unless numeric flux is also present.
    """
    for key in ('incident_irradiance_mw_cm2','pin_mw_cm2','irradiance_mw_cm2'):
        try:
            x=float(row.get(key))
            if math.isfinite(x) and x>0:return x, 'ROW_EXPLICIT_'+key
        except (ValueError,TypeError):pass
    # Search a J-V/simulator-associated passage; a distant test intensity may
    # apply to stability testing rather than J-V. Caller can also supply
    # 'jv_irradiance_context' explicitly for a particular figure/measurement.
    context=str(row.get('jv_irradiance_context') or '')
    if not context:
        lines=source_text.splitlines()
        selected=[]
        for i,line in enumerate(lines):
            if re.search(r'(?i)J\s*[-–]\s*V|current\s*density.{0,30}voltage|solar\s*simulator|photovoltaic\s*measurement',line):
                selected.append(' '.join(lines[max(0,i-1):min(len(lines),i+2)]))
        context=' '.join(selected[:30])
    for match in _POWER_NUM.finditer(context):
        val=float(match.group(1));unit=match.group(2).lower().replace(' ','')
        if 'mw' in unit: mw=val
        elif 'kw' in unit: mw=val*100.
        else: mw=val/10.
        if math.isfinite(mw) and mw>0:return mw,'PDF_EXPLICIT_IRRADIANCE_CONTEXT'
    if _SUN_WORDS.search(context):
        return 100., 'ONE_SUN_TERMINOLOGY_100_MW_CM2'
    return 100., 'ASSUMED_ONE_SUN_100_MW_CM2_NOT_REPORTED'

def _audit_file(rows,main_pdf):
    env=os.environ.get('JV_AUDIT_DIR','').strip()
    folder=Path(env) if env else Path(main_pdf).parent/'jv_graph_audit'
    try:folder.mkdir(parents=True,exist_ok=True)
    except OSError:return None
    return folder/(Path(main_pdf).stem+'_adaptive_jv.jsonl')

def _page_figure_architecture(plain):
    """Detect architecture from figure caption, never from a PDF/DOI list.

    Returns None if source contains a mixed-architecture caption or no
    reliable architecture evidence. This is used as a safeguard, not a
    numerical plotting condition.
    """
    from context_device_evidence_linker import architecture
    captions=re.findall(r'(?is)\bfig(?:ure)?\.?\s*\d+\s*[|:]\s*(.{0,280})',str(plain))
    kinds={architecture(c) for c in captions if architecture(c)}
    return next(iter(kinds)) if len(kinds)==1 else None


def _row_legend_aliases(row,rows,figure_architecture):
    """Publication-local visual legend aliases, with unique group membership.

    In particular, 'with X' and 'X' are equivalent only when the same
    architecture has no competing original category X. Does not infer
    material names from the paper title or prescribe known formulations.
    """
    from context_device_evidence_linker import normalized
    name=normalized(row.get('device_category'))
    row_arch=str(row.get('architecture') or row.get('device_architecture') or '').lower()
    if figure_architecture and row_arch and figure_architecture!=row_arch:return []
    aliases=[name]
    stripped=re.sub(r'(?i)^(?:with|treated|modified|passivated|optimized|by)\s+', '',name).strip()
    if stripped!=name and len(stripped)>=3:aliases.append(stripped)
    # A legend alias must resolve uniquely among rows compatible with the
    # figure's source architecture. A different device must never acquire it.
    pool=[r for r in rows if (not figure_architecture or
        str(r.get('architecture') or r.get('device_architecture') or '').lower()==figure_architecture)]
    out=[]
    for item in aliases:
        rivals=0
        for r in pool:
            other=normalized(r.get('device_category'))
            terms={other,re.sub(r'(?i)^(?:with|treated|modified|passivated|optimized|by)\s+','',other).strip()}
            if item in terms:rivals+=1
        if rivals==1:out.append(item)
    return out

def recover(rows,main_pdf,supplements=()):
    """Existing pipeline API: mutate missing values only with trustworthy
    category/figure links; save full candidate and failure diagnostics.
    Graph-only candidates do not overwrite source-reported PCE or measured FF.
    """
    updates=0;audit=[]
    sources=[main_pdf,*supplements]
    for src in sources:
        if Path(src).suffix.lower()!='.pdf':continue
        try:doc=fitz.open(str(src))
        except Exception as e:
            audit.append({'file':str(src),'status':'PDF_OPEN_ERROR','error':str(e)});continue
        with doc:
            for page in doc:
                native=page.get_text('words',sort=True)
                # Skip pages without any J-V semantic evidence. Use both text
                # and OCR, because figure labels may be image-only.
                plain=page.get_text()
                if not re.search(r'voltage|potential|current density|j[-–]v|Jsc|Voc',plain,re.I) and not page.get_images():
                    continue
                try:
                    words=_unique_words(native+ocr_page_words(page,zoom=3))
                except Exception as e:
                    audit.append({'file':str(src),'page':page.number+1,'status':'OCR_ERROR','error':str(e)});continue
                if not any(VOLTAGE_LABEL.fullmatch(str(w[4]).strip(' ():')) for w in words):continue
                page_figure_arch=_page_figure_architecture(plain)
                axeslist=_candidate_axes(words,page.rect.width,page.rect.height)
                if not axeslist:
                    audit.append({'file':Path(src).name,'page':page.number+1,'status':'AXES_NOT_CALIBRATED'});continue
                zoom=4.0
                try:
                    pix=page.get_pixmap(matrix=fitz.Matrix(zoom,zoom),alpha=False)
                    rgb=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,pix.n)[:,:,:3]
                    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
                except Exception as e:
                    audit.append({'file':Path(src).name,'page':page.number+1,'status':'RENDER_ERROR','error':str(e)});continue
                for panel,ax in enumerate(axeslist,1):
                    for row in rows:
                        name=str(row.get('device_category') or '')
                        legend_aliases=_row_legend_aliases(row,rows,page_figure_arch)
                        colors={_legend_color(words,hsv,ax,a,zoom) for a in legend_aliases}
                        colors.discard(None)
                        color=next(iter(colors)) if len(colors)==1 else None
                        entry={'file':Path(src).name,'page':page.number+1,'panel':panel,'device':name,
                               'figure_architecture':page_figure_arch,'legend_aliases':legend_aliases,
                               'axes':{k:ax[k] for k in ('xmin','xmax','ytop','ybottom','x_slope','x_intercept','y_slope','y_intercept')}}
                        if color is None:
                            entry['status']='NO_UNAMBIGUOUS_DEVICE_LEGEND';audit.append(entry);continue
                        entry['color']=color
                        curve,status=_trace_color(hsv,ax,color,zoom)
                        if curve is None:
                            entry['status']=status;audit.append(entry);continue
                        incident,incident_source=_irradiance(row,plain)
                        m,status=_physics(*curve,incident)
                        entry['status']=status
                        if m is None:audit.append(entry);continue
                        m['jv_graph_irradiance_source']=incident_source
                        entry['values']=m
                        # Flag scan ambiguity. A graph may contain F/R of same
                        # color, or direction may be specified only in caption.
                        # Therefore never set HI from a single trace here.
                        entry['scan_direction']='UNDETERMINED'
                        row.setdefault('adaptive_jv_candidates_json','')
                        try:old=json.loads(row['adaptive_jv_candidates_json']) if row['adaptive_jv_candidates_json'] else []
                        except (TypeError,ValueError):old=[]
                        old.append({'source':entry['file'],'page':entry['page'],'panel':panel,
                                    'color':color,'status':status,**m})
                        row['adaptive_jv_candidates_json']=json.dumps(old,ensure_ascii=False)
                        # Avoid overriding measured sets or mixing scan-qualified
                        # values. Mark as candidate, not auto-selection, unless
                        # no existing numeric JV value exists at all.
                        existing=any(row.get(k) not in (None,'') for k in ('pce0','voc0','jsc0','ff0','pce_jv_pct'))
                        if existing:
                            entry['assignment']='AUDIT_ONLY_EXISTING_SOURCE_VALUES';audit.append(entry);continue
                        # An unnamed scan cannot safely become the reverse scan
                        # for ML. Keep it as a trace candidate for inspection.
                        entry['assignment']='AUDIT_ONLY_SCAN_DIRECTION_UNDETERMINED'
                        audit.append(entry)
    outfile=_audit_file(rows,main_pdf)
    if outfile is not None:
        try:
            with outfile.open('w',encoding='utf-8') as f:
                for item in audit:f.write(json.dumps(item,ensure_ascii=False)+'\n')
        except OSError:pass
    return updates

# Convenience for independent numerical tests and manual inspection.
def physics_from_points(voltage,current,irradiance_mw_cm2=None):
    v=np.asarray(voltage,dtype=float);j=np.asarray(current,dtype=float)
    valid=np.isfinite(v)&np.isfinite(j);v=v[valid];j=j[valid]
    if len(v)<2:return None,'SHORT_TRACE'
    order=np.argsort(v)
    incident,provenance=_irradiance({'incident_irradiance_mw_cm2':irradiance_mw_cm2})
    result,status=_physics(v[order],j[order],incident)
    if result is not None:result['jv_graph_irradiance_source']=provenance
    return result,status
