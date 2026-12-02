"""Source-only raster figure fallback for image-only multi-panel PV ageing plots.

No DOI, filename, category, measurement, panel-number or pixel-coordinate
recipes. All geometric axes, device labels and observations derive from the
actual page image and its printed tick labels. Uncertain results are REVIEW,
not ML training data. Annotations for provenance are retained.
"""
from __future__ import annotations
import re, json, subprocess, tempfile
from pathlib import Path
from collections import defaultdict
import fitz, cv2, numpy as np

NUMBER = re.compile(r'^\d{1,5}(?:[.,]\d{1,3})?$')

def _ocr(rgb):
    import pytesseract
    from PIL import Image
    raw=pytesseract.image_to_data(Image.fromarray(rgb),config='--psm 11',output_type=pytesseract.Output.DICT)
    words=[]
    for i,s in enumerate(raw['text']):
        if not s.strip():continue
        words.append(dict(t=s.strip(),x=raw['left'][i],y=raw['top'][i],w=raw['width'][i],h=raw['height'][i],conf=float(raw['conf'][i])))
    return words

def _num(s):
    s=s.strip().replace(',','.')
    if re.fullmatch(r'[Oo]\.\d',s):s='0'+s[1:]
    if not NUMBER.fullmatch(s):return None
    try:return float(s)
    except ValueError:return None

def _image(page,scale=3.0):
    pix=page.get_pixmap(matrix=fitz.Matrix(scale,scale),alpha=False)
    return np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,3).copy()

def _axis_groups(words,W,H):
    """Find individual time-axis tick rows, including shared x-axis title."""
    time_words=[w for w in words if w['t'].lower()=='time']
    candidates=[]
    for label in time_words:
        cx=label['x']+label['w']/2
        if not any(w['t'].lower().strip('()') in ('h','hours','hour') and
                   abs(w['y']-label['y'])<22 and 0<w['x']-label['x']<125 for w in words):continue
        ys=[w for w in words if label['y']-43<w['y']<label['y']-10 and abs(w['x']-cx)<min(600,W*.42) and
             _num(w['t']) is not None and _num(w['t'])>=0]
        clusters=[]
        for w in sorted(ys,key=lambda z:z['y']):
            g=next((g for g in clusters if abs(np.median([q['y'] for q in g])-w['y'])<12),None)
            if g is None:clusters.append([w])
            else:g.append(w)
        opts=[]
        for g in clusters:
            g=sorted(g,key=lambda z:z['x']);values=np.array([_num(w['t']) for w in g],float)
            xs=np.array([w['x']+w['w']/2 for w in g],float)
            # Adjacent panels can have tick rows on the same baseline: split
            # at a resetting numeric sequence or an implausibly wide gap.
            segments=[];seg=[]
            for k,w in enumerate(g):
                if seg and (_num(w['t'])<=_num(seg[-1]['t']) or w['x']-seg[-1]['x']>max(175,.25*W)):
                    segments.append(seg);seg=[]
                seg.append(w)
            if seg:segments.append(seg)
            for seg in segments:
                if len(seg)<3:continue
                xx=np.array([w['x']+w['w']/2 for w in seg]);vv=np.array([_num(w['t']) for w in seg])
                if vv.max()<80 or np.any(np.diff(vv)<=0):continue
                m,b=np.polyfit(xx,vv,1)
                if m<=0 or np.max(abs(m*xx+b-vv))>max(14,.032*vv.max()):continue
                zero=-b/m
                if not (0<zero<W and xx.min()-max(300,.28*W)<zero<xx.min()+45):continue
                center=(xx.min()+xx.max())/2
                opts.append((abs(center-cx),dict(x0=zero,x1=float(xx.max()+min(15,(xx.max()-xx.min())/10)),x_slope=m,x_bias=b,xmax=float(vv.max()),baseline=float(np.median([w['y'] for w in seg])-12),tick_count=len(seg),title_x=cx)))
        if opts:
            ax=min(opts,key=lambda x:x[0])[1]
            if not any(abs(ax['x0']-q['x0'])<60 and abs(ax['baseline']-q['baseline'])<20 for q in candidates):candidates.append(ax)
    return candidates

def _yaxis(words,ax):
    bottom=ax['baseline']; x0=ax['x0']
    possible=[]
    for w in words:
        x=w['x']+w['w']/2; y=w['y']+w['h']/2
        if not (x0-95<x<x0-7 and bottom-440<y<bottom-5):continue
        val=_num(w['t'])
        # OCR sometimes joins a plot border/tick to a fractional value,
        # producing e.g. '60.7' for the printed '0.7'. Only repair in the
        # narrow Y tick band when neighboring ticks independently show
        # a fractional normalized-PCE axis.
        m_fraction=re.search(r'0\.[0-9]$',w['t'])
        if m_fraction and (val is None or val>2):
            nearby=[z for z in words if abs(z['x']-w['x'])<18 and
                    abs(z['y']-w['y'])<210 and _num(z['t']) is not None and
                    .3<=_num(z['t'])<=1.5]
            if nearby:val=float(m_fraction.group(0))
        if val is None and re.fullmatch(r'[Oo]?[0-9]',w['t']):
            val=float(w['t'].replace('o','0').replace('O','0'))/10
        if val is None:continue
        # 0--1.5 normalized fraction, 0--100 percentage, or 5--35 PCE.
        if not 0<=val<=110:continue
        if 2<val<10 and '.' not in w['t'] and any(_num(q['t']) is not None and .4<_num(q['t'])<=1.5 for q in words if abs(q['x']-w['x'])<12 and abs(q['y']-w['y'])<170):val/=10
        possible.append((y,val,x))
    best=None
    from itertools import combinations
    for grp in (possible,):
        for a,b in combinations(grp,2):
            if abs(a[0]-b[0])<35 or abs(a[2]-b[2])>18:continue
            m=(b[1]-a[1])/(b[0]-a[0]);inter=a[1]-m*a[0]
            if not (-.3<m<-.0005):continue
            consistent=[q for q in grp if abs(q[2]-a[2])<20 and abs(m*q[0]+inter-q[1])<max(.06,.04*max(a[1],b[1]))]
            if len(consistent)<2:continue
            ylo=min(q[0] for q in consistent)
            yhi=max(q[0] for q in consistent)
            if yhi-ylo<70:continue
            if m*bottom+inter < -.15:continue
            score=(len(consistent),yhi-ylo)
            if best is None or score>best[0]:best=(score,dict(y_slope=m,y_bias=inter,top=max(0,ylo-20),bottom=bottom,y_ticks=len(consistent),observed_y_max=max(q[1] for q in consistent)))
    return best[1] if best else None

def _hsv_mask(rgb,color):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    if color=='red':return (cv2.inRange(hsv,(0,85,65),(12,255,255)) | cv2.inRange(hsv,(170,85,65),(180,255,255)))>0
    if color=='orange':return cv2.inRange(hsv,(12,70,60),(31,255,255))>0
    if color=='blue':return cv2.inRange(hsv,(90,55,55),(137,255,255))>0
    if color=='purple':return cv2.inRange(hsv,(135,55,55),(168,255,255))>0
    return None

def _legend_names(words,ax,rgb):
    """Use same-color legend swatches to anchor local device labels."""
    mapping={}
    ymin=ax['top'];ymax=ax['bottom'];left=ax['x0'];right=ax['x1']
    for color in ('red','blue','orange','purple'):
        mask=_hsv_mask(rgb,color)
        choices=[]
        for w in words:
            if not(left+12 < w['x'] < right and ymin+.44*(ymax-ymin)<w['y']<ymax-15):continue
            if not re.search('[A-Za-z]',w['t']) or w['t'].lower() in ('time','pce','normalized','with','without','forward','reverse'):continue
            # Look left of printed label, not elsewhere in the graph.
            x0=max(0,w['x']-64);x1=max(0,w['x']-4)
            y0=max(0,w['y']-4);y1=min(rgb.shape[0],w['y']+w['h']+4)
            evidence=int(mask[y0:y1,x0:x1].sum())
            if evidence>=8:choices.append((evidence,w))
        if not choices:continue
        for _,w in sorted(choices,key=lambda z:-z[0])[:5]:
            line=sorted([q for q in words if abs(q['y']-w['y'])<12 and q['x']>=w['x']-75 and q['x']<min(right,w['x']+270)],key=lambda q:q['x'])
            label=' '.join(q['t'] for q in line if re.search(r'[A-Za-z@/\-]',q['t']))
            label=re.split(r'(?i)\b(?:N-i-p|atmosphere|Time|65°C|AM1)\b',label)[0].strip(' -')
            label=re.sub(r'^WO(?=[A-Z]{2,})', 'W/O ', label)
            label=re.sub(r'^[e•]\s+(?=W)', '', label, flags=re.I)
            label=re.sub(r'^WO(?=[A-Z]{2,})', 'W/O ', label)
            if len(re.sub(r'[^A-Za-z]','',label))>=4 and not re.fullmatch(r'(?i)(?:time|hours?|normalized|retention|efficiency|pce|voc|jsc|current|voltage|am|nm|cm)',label):
                mapping[color]=label[:90];break
    return mapping

def _has_discrete_markers(rgb,ax):
    # Printed error-bar/marker graphs have sparse 1--3 px connector lines
    # between enlarged markers, whereas continuous MPPT telemetry forms a
    # dense stroke at essentially every column. No paper-specific rule.
    ratios=[]
    for color in ('red','blue','orange','purple'):
        mask=_hsv_mask(rgb,color)
        roi=mask[int(ax['top']+10):int(ax['bottom']-14),int(ax['x0']+10):int(ax['x1']-8)]
        if roi.size==0:continue
        v=roi.sum(axis=0);pos=v[v>0]
        if len(pos)>.45*roi.shape[1]:ratios.append(float(np.median(pos)))
    return bool(ratios and np.median(ratios)<=4.5)

def _series(rgb,ax,color,discrete=False):
    mask=_hsv_mask(rgb,color)
    if mask is None:return []
    xa=int(max(0,ax['x0']+5));xb=int(min(rgb.shape[1],ax['x1']-5))
    ya=int(max(0,ax['top']+4));yb=int(min(rgb.shape[0],ax['bottom']-5))
    if xb-xa<100 or yb-ya<60:return []
    roi=mask[ya:yb,xa:xb]
    # Restrict to axes and suppress overly large connected OCR/legend regions.
    xs=[]
    for x in range(3,roi.shape[1]-3):
        col=roi[:,x-2:x+3]
        yy=np.where(col)[0]
        if len(yy)<2:continue
        # Avoid text legend/axis blocks (much thicker than a trace).
        if len(yy)>115:continue
        # Split multiple colored objects in the same x slice. Select the
        # uppermost thin trace rather than text/legend symbols below it.
        yy=np.sort(yy)
        cuts=np.where(np.diff(yy)>5)[0]+1
        clusters=[q for q in np.split(yy,cuts) if len(q)>=2]
        if not clusters:continue
        valid=[q for q in clusters if len(q)<=105]
        if not valid:continue
        upper=min(valid,key=lambda q:np.median(q))
        xs.append((x,float(np.median(upper)),len(upper)))
    if not xs:return []
    if discrete:
        # Peaks in local color occupancy correspond to plotted circular markers;
        # thin connector lines count as background, error-bar caps are discarded
        # by local/nonmaximum suppression and minimum spacing.
        import scipy.signal
        counts=np.zeros(roi.shape[1])
        for x,y,n in xs:counts[x]=n
        from scipy.ndimage import gaussian_filter1d
        smooth=gaussian_filter1d(counts.astype(float),1.2)
        peaks,_=scipy.signal.find_peaks(smooth,height=max(4,np.percentile(smooth[smooth>0],75)),distance=max(8,int(roi.shape[1]/45)),prominence=1.1)
        picked=[]
        for x in peaks:
            band=roi[:,max(0,x-4):min(roi.shape[1],x+5)]
            yy=np.where(band)[0]
            if len(yy)<7:continue
            # Use densest horizontal rows near the symbol and ignore the long
            # vertical whisker. The final median must be visual-QC approved.
            hist=np.bincount(yy,minlength=roi.shape[0])
            y=int(np.argmax(np.convolve(hist,np.ones(5),mode='same')))
            picked.append((x+xa,y+ya))
    else:
        # Genuine continuous MPPT curves are measured lines. Use a sparse time
        # grid; center pixels only, with outlier rejection.
        picked=[]
        lookup={x:(y,n) for x,y,n in xs}
        for x in np.linspace(10,roi.shape[1]-10,min(180,max(50,roi.shape[1]//4))).astype(int):
            pts=[lookup[j][0] for j in range(x-2,x+3) if j in lookup]
            if pts:picked.append((x+xa,np.median(pts)+ya))
    out=[]
    for x,y in picked:
        t=ax['x_slope']*x+ax['x_bias'];v=ax['y_slope']*y+ax['y_bias']
        if np.isfinite(t) and np.isfinite(v) and -1<=t<=ax['xmax']*1.02 and 0<=v<=110:
            out.append((round(max(0,float(t)),2),round(float(v),5)))
    return sorted({t:y for t,y in out}.items())

def _figure_pages(doc):
    # Most manuscripts place figures at the end; others embed them with text.
    # Inspect all pages for real figure evidence, without a fixed page number.
    found=[]
    for i,page in enumerate(doc):
        txt=page.get_text('text')
        pictures=page.get_images(full=True)
        if not pictures and len(page.get_drawings())<120:continue
        if re.search(r'(?i)\bFig(?:ure)?\.?\s*\d+\b|\btime\s*\(h\)|stability|MPPT|aging',txt) or \
           (len(txt)<180 and pictures and i>len(doc)//2):found.append(i)
    return found

def discover(pdf,doi='',title='',supplements=(),max_pages=12):
    """Return source-derived REVIEW rows; no training-ready claim or fitted T80."""
    from pipeline import observed_t80
    all_traces=defaultdict(list); audit=[]
    for path in [pdf,*supplements]:
        path=Path(path)
        if path.suffix.lower()!='.pdf' or not path.exists():continue
        with fitz.open(path) as doc:
            pages=_figure_pages(doc)
            for pi in pages[:max_pages]:
                page=doc[pi]
                try:
                    rgb=_image(page,3);words=_ocr(rgb)
                    if not any(w['t'].lower()=='time' for w in words):continue
                    axes=_axis_groups(words,rgb.shape[1],rgb.shape[0]);
                    for ax in axes:
                        ya=_yaxis(words,ax)
                        if not ya:continue
                        ax.update(ya)
                        # Do not confuse J-V or short-duration SPO with aging.
                        if ax['xmax']<60:continue
                        names=_legend_names(words,ax,rgb)
                        if len(names)<2:continue
                        # If a panel contains visible marker error bars, sample
                        # markers only. Otherwise treat measured MPP as continuous.
                        local=' '.join(w['t'] for w in words if ax['x0']-20<w['x']<ax['x1']+80 and ax['top']<w['y']<ax['bottom']+70)
                        discrete=_has_discrete_markers(rgb,ax) or bool(re.search(r'(?i)error\s+bars?',local))
                        for color,label in names.items():
                            points=_series(rgb,ax,color,discrete=discrete)
                            if len(points)<6:continue
                            unit='NORMALIZED_0_1' if ax['observed_y_max']<=1.6 else ('ABSOLUTE_PCE' if ax['observed_y_max']<=35 else 'RETENTION_PERCENT')
                            t=np.array([p[0] for p in points]);v=np.array([p[1] for p in points]);
                            if unit=='ABSOLUTE_PCE':ret=100*v/max(v[0],1e-9)
                            elif unit=='NORMALIZED_0_1':ret=100*v
                            else:ret=v
                            # Do not assign a protocol solely from geometry.
                            trace={'pdf':path.name,'page':pi+1,'figure':'Figure time-versus-PCE panel',
                                'protocol':'SOURCE_CAPTION_REVIEW_REQUIRED','measurement_mode':'MARKERS' if discrete else 'CONTINUOUS',
                                'metric':unit,'n_points':len(points),'time_h':t.tolist(),
                                'raw_plot_y':v.tolist(),'retention_pct':np.round(ret,4).tolist(),
                                't_start_h':float(t[0]),'t_end_h':float(t[-1]),
                                'retention_last_pct':float(ret[-1]),
                                'observed_t80_candidate_h':observed_t80(t,ret),'observed_t80_h':None,'fits':[],
                                'fit_status':'WAITING_FOR_VISUAL_QC',
                                'normalization_source':'PUBLISHED_NORMALIZED' if unit!='ABSOLUTE_PCE' else 'RELATIVE_TO_FIRST_DIGITIZED_PCE',
                                'digitization_quality_flags':['OCR_AXIS_CALIBRATION','NEEDS_VISUAL_REVIEW','DEVICE_LABEL_FROM_SAME_FIGURE'],
                                'graph_axis_json':json.dumps({k:float(v) for k,v in ax.items() if isinstance(v,(int,float,np.floating))}),
                                'source_device_color':color}
                            all_traces[label].append(trace)
                            audit.append(dict(file=path.name,page=pi+1,category=label,color=color,n_points=len(points),unit=unit,status='PRELIMINARY'))
                except Exception as exc:
                    audit.append(dict(file=path.name,page=pi+1,status='OCR_FIGURE_ERROR',reason=str(exc)[:120]))
    rows=[]
    for name,traces in all_traces.items():
        primary=max(traces,key=lambda x:x['t_end_h'])
        rows.append(dict(doi=doi,article_title=title,pdf_file=Path(pdf).name,device_category=name,
            category_id='image_'+re.sub('[^a-z0-9]+','_',name.lower()).strip('_'),
            extraction_method='STABILITY_FIRST_RASTER_FIGURE_OCR_REVIEW',
            stability_experiment_count=len(traces),primary_stability_figure=primary['figure'],
            primary_stability_protocol=primary['protocol'],primary_stability_conditions='REVIEW_SOURCE_CAPTION',
            final_retention_pct=primary['retention_last_pct'],final_aging_time_h=primary['t_end_h'],
            stability_endpoint=str((primary['retention_last_pct'],primary['t_end_h'])),
            stability_data_json=json.dumps(traces),observed_t80_h=None,
            t80_status='PRELIMINARY_SOURCE_FIGURE',retention_reference=primary['normalization_source'],
            stability_measurement=primary['metric'],fit_traces_successful=0,
            digitization_quality_status='PRELIMINARY_EXCLUDE_FROM_ML_UNTIL_VISUAL_REVIEW',
            ml_training_ready=False,pce0=None,voc0=None,jsc0=None,ff0=None))
    return rows,audit
