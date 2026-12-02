"""General source-derived rescue for native PDF vector/raster normalized ageing charts.

Discovers axes from printed ticks, legend swatch colors from the figure, and
measured color trajectories from page rendering. No article identifiers or
stored measurements. Always marks outputs as preliminary until visual QC.
"""
from pathlib import Path
from collections import defaultdict
import re, json
import numpy as np
import cv2
import fitz

_COLORS=('red','orange','blue','purple','green')

def _number(t):
    try:
        v=float(t.replace(',','').replace('−','-'))
        return v if np.isfinite(v) else None
    except (ValueError,TypeError):return None

def _color(hsv):
    h,s,v = [int(x) for x in hsv]
    if s<55 or v<60:return None
    if h<=12 or h>=171:return 'red'
    if 12<h<=30:return 'orange'
    if 89<=h<=139:return 'blue'
    if 139<h<=170:return 'purple'
    if 32<=h<=87:return 'green'
    return None

def _render(page,scale=3):
    pix=page.get_pixmap(matrix=fitz.Matrix(scale,scale),alpha=False)
    rgb=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,pix.n)[:,:,:3].copy()
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)

def _swatch(hsv,word,scale):
    # A legend symbol appears immediately left of its text (scoped by row).
    x=int(word[0]*scale); y=int((word[1]+word[3])*scale/2)
    a=max(0,x-int(22*scale));b=max(0,x-int(2*scale))
    c=max(0,y-int(6*scale));d=min(hsv.shape[0],y+int(6*scale))
    values=defaultdict(int)
    for row in hsv[c:d:2,a:b:2]:
        for pixel in row:
            name=_color(pixel)
            if name:values[name]+=1
    if not values:return None
    name,n=max(values.items(),key=lambda v:v[1])
    return name if n>=3 else None

def _axes(page):
    words=page.get_text('words');n=[]
    for w in words:
        v=_number(w[4]);
        if v is not None:n.append((.5*(w[0]+w[2]),.5*(w[1]+w[3]),v,w))
    # Rotated 'Normalized PCE' and horizontally printed Time (h) must be local
    # to one graph. Other plots on the page do not qualify.
    labels=[w for w in words if re.search(r'(?i)^normalized$',w[4])]
    panels=[]
    for lab in labels:
        lx=(lab[0]+lab[2])/2; ly=(lab[1]+lab[3])/2
        fractions=[q for q in n if lx+6<q[0]<lx+45 and abs(q[1]-ly)<100 and -0.05<=q[2]<=1.5]
        if len(fractions)<3:continue
        # x tick rows are printed below the y=0 baseline.
        yzero=[q for q in fractions if abs(q[2])<.03]
        if not yzero:continue
        baseline=max(q[1] for q in yzero)
        options=[]
        for line_y in np.arange(baseline+6,baseline+26,3):
            ticks=[q for q in n if abs(q[1]-line_y)<6 and q[0]>lx+85 and 50<=q[2]<=100000]
            if len(ticks)<3:continue
            ticks=sorted(ticks,key=lambda q:q[0]); runs=[];seg=[]
            for q in ticks:
                if seg and q[2]<=seg[-1][2]:runs.append(seg);seg=[]
                seg.append(q)
            if seg:runs.append(seg)
            for run in runs:
                if len(run)<3:continue
                xx=np.array([z[0] for z in run]);tt=np.array([z[2] for z in run])
                slope,inter=np.polyfit(xx,tt,1)
                if slope<=0 or np.max(abs(slope*xx+inter-tt))>max(12,.03*max(tt)):continue
                left=-inter/slope
                if not(lx+35<left<xx[0]+15):continue
                options.append((len(run),-abs(line_y-(baseline+12)),left,slope,inter,run))
        if not options:continue
        _,_,left,tslope,tinter,run=max(options,key=lambda z:z[:2])
        ypts=[q for q in fractions if abs(q[0]-(lx+17))<22 and q[1]<=baseline+4]
        # Keep consistent x band; exclude 0.0 values from nearby plot panels.
        ypts=[q for q in ypts if abs(q[0]-np.median([z[0] for z in ypts]))<12]
        if len(ypts)<3:continue
        ym,yb=np.polyfit([z[1] for z in ypts],[z[2] for z in ypts],1)
        if ym>=0 or np.max(abs(ym*np.array([z[1] for z in ypts])+yb-np.array([z[2] for z in ypts])))>.08:continue
        upper=(1.0-yb)/ym; lower=(0-yb)/ym
        if not (upper<lower and lower-upper>25):continue
        # The printed axis's right boundary is inferred from numeric x ticks.
        # Extend beyond final major tick by at most one tick step.
        step=np.median(np.diff([z[0] for z in run]))
        right=min(page.rect.width-6,max(z[0] for z in run)+.55*step)
        panel=dict(x0=left,x1=right,y0=upper,y1=lower,xt=tslope,xb=tinter,ym=ym,yb=yb, words=words)
        if not any(abs(p['x0']-left)<15 and abs(p['y0']-upper)<20 for p in panels):panels.append(panel)
    return panels

def detect(pdf):
    result=[]
    with fitz.open(pdf) as doc:
        for page in doc:
            if len(page.get_drawings())<70 and len(page.get_images())==0:continue
            page_text=page.get_text('text')
            if not re.search(r'(?i)normalized\s+pce|normalized\s+efficiency',page_text):continue
            for a in _axes(page):
                hsv=_render(page,3)
                labels={}
                # Source figure legend: individual colored swatch and next text.
                for w in a['words']:
                    if not (a['x0']+.35*(a['x1']-a['x0'])<w[0]<a['x1']-12 and a['y0']+.2*(a['y1']-a['y0'])<w[1]<a['y1']-5):continue
                    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9@_+/\-]{1,40}',w[4]):continue
                    if w[4].lower() in ('time','normalized','pce','hours','initial','aged','controlscan','voltage'):continue
                    color=_swatch(hsv,w,3)
                    if color and color not in labels:labels[color]=w[4]
                if not labels:continue
                plot_colors={}
                for color in labels:
                    xs=np.arange(int((a['x0']+2)*3),int((a['x1']-2)*3),9)
                    positions=[];prior=None
                    for px in xs:
                        pix=hsv[max(0,int((a['y0']-3)*3)):int((a['y1']+2)*3),max(0,px-2):px+3]
                        mask=np.fromiter((_color(c)==color for c in pix.reshape(-1,3)),dtype=bool,count=pix.size//3).reshape(pix.shape[:2]); counts=mask.sum(axis=1)
                        possible=np.where(counts>=2)[0]
                        if not len(possible):continue
                        yy=possible+max(0,int((a['y0']-3)*3))
                        if prior is None:
                            # Color curves begin at or near normalized PCE=1.
                            yy=yy[np.abs(yy-a['y0']*3)<30]
                            if not len(yy):continue
                            chosen=int(np.median(yy))
                        else:
                            yy=yy[np.abs(yy-prior)<=21]
                            if not len(yy):continue
                            chosen=int(yy[np.argmin(abs(yy-prior))])
                        prior=chosen
                        t=a['xt']*(px/3)+a['xb']; v=a['ym']*(chosen/3)+a['yb']
                        if t>=0 and -.03<=v<=1.12:positions.append((round(float(t),3),round(float(v),5)))
                    if len(positions)>=12 and positions[-1][0]-positions[0][0]>80:
                        # Restrict impossible spikes and eliminate duplicate x coordinates.
                        values=np.asarray(positions)
                        if np.quantile(values[:,1],.9)<.3:continue
                        plot_colors[color]=positions
                if not plot_colors:continue
                # Source text near panel, not publication-specific time or names.
                local=page.get_text('text',clip=fitz.Rect(max(0,a['x0']-65),max(0,a['y0']-15),a['x1']+8,min(page.rect.height,a['y1']+70)))
                for color,pts in plot_colors.items():
                    result.append(dict(source_file=Path(pdf).name,source_page=page.number+1,device_label=labels[color],color=color,points=pts,protocol='ISOS-L-1' if re.search(r'ISOS[- ]L[- ]1',local,re.I) else 'ISOS-L_OR_MPP',source_context=local[:500],status='PRELIMINARY_VECTOR_SOURCE_AXES'))
    return result

def to_rows(candidates,doi,title,main_file):
    grouped=defaultdict(list)
    for c in candidates:grouped[c['device_label']].append(c)
    rows=[]
    for name,traces in grouped.items():
        studies=[]
        for c in traces:
            pts=c['points']; initial=pts[0][1];last=pts[-1][1]
            if not pts or initial<=0:continue
            studies.append(dict(figure=f"Page {c['source_page']}",page=c['source_page'],pdf=c.get('source_file',''),protocol=c['protocol'],conditions='SOURCE FIGURE; confirm test conditions',metric='PCE_NORMALIZED',n_points=len(pts),time_h=[p[0] for p in pts],retention_pct=[round(p[1]*100,4) for p in pts],raw_plot_y=[p[1] for p in pts],t_start_h=pts[0][0],t_end_h=pts[-1][0],retention_last_pct=last*100,retention_reference='PUBLISHED_NORMALIZED_0_TO_1',source_device_color=c.get('color'),digitization_quality_flags=['PRELIMINARY_NATIVE_FIGURE_REVIEW_REQUIRED']))
        if not studies:continue
        primary=max(studies,key=lambda q:q['t_end_h'])
        rows.append(dict(doi=doi,article_title=title,pdf_file=str(main_file),device_category=name,category_id='native_figure_'+re.sub(r'[^a-z0-9]+','_',name.lower()).strip('_'),extraction_method='VECTOR_FIGURE_STABILITY_FIRST_PRELIMINARY',stability_experiment_count=len(studies),primary_stability_figure=primary['figure'],primary_stability_protocol=primary['protocol'],primary_stability_conditions=primary['conditions'],primary_stability_metric='PCE_NORMALIZED',final_retention_pct=primary['retention_last_pct'],final_aging_time_h=primary['t_end_h'],stability_endpoint=str((round(primary['retention_last_pct'],2),round(primary['t_end_h'],2))),stability_data_json=json.dumps(studies),pce0=None,voc0=None,jsc0=None,ff0=None,retention_reference='PUBLISHED_NORMALIZED_0_TO_1',digitization_quality_status='PRELIMINARY_VECTOR_PAGE_NEEDS_QC',ml_training_ready=False,category_legend_source='SOURCE_FIGURE_LEGEND',digitization_quality_flags_json=json.dumps(primary['digitization_quality_flags'])))
    return rows
