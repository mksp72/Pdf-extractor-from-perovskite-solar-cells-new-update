"""Generic source-only native PDF stability plot reader.

Uses PDF numeric tick geometry and same-panel legend swatches. No DOI, article,
material, figure/page, or coordinate presets. Data remain provisional for QC.
"""
from __future__ import annotations
from pathlib import Path
import re,json,math
import fitz, numpy as np, cv2
from collections import defaultdict

NUM = re.compile(r'^[−-]?\d+(?:[.,]\d+)?$')

def number(s):
    s=s.replace('−','-').replace(',','').strip()
    if not NUM.fullmatch(s):return None
    try:return float(s)
    except ValueError:return None

def _clusters(words, key, tolerance):
    groups=[]
    for q in sorted(words,key=key):
        v=key(q)
        group=next((a for a in groups if abs(np.median([key(t) for t in a])-v)<tolerance),None)
        if group is None:groups.append([q])
        else:group.append(q)
    return groups

def _axes(page):
    words=page.get_text('words'); plot_words=[q for q in words if number(q[4]) is not None]
    labels=[q for q in words if re.fullmatch(r'(?i)normalized|retention|PCE',q[4])]
    if not labels:return []
    result=[]
    # Group numeric tick labels on common horizontal baselines. The zero tick
    # is optional; x=0 is inferred from the source tick-value fit.
    for row in _clusters(plot_words,lambda q:(q[1]+q[3])/2,5):
        v=[q for q in sorted(row,key=lambda q:q[0]) if number(q[4]) is not None and 0<=number(q[4])<=100000]
        if len(v)<3:continue
        for start in range(len(v)):
            for end in range(start+3,min(len(v),start+10)+1):
                seg=v[start:end];xx=np.array([(w[0]+w[2])/2 for w in seg]);yy=np.array([number(w[4]) for w in seg]);
                if yy.max()<80 or len(np.unique(yy))!=len(yy) or np.any(np.diff(yy)<=0):continue
                m,b=np.polyfit(xx,yy,1)
                if not (m>0 and np.max(np.abs(m*xx+b-yy))<max(8,.018*yy.max())):continue
                x0=-b/m; x1=min(page.rect.width-8,xx[-1]+.5*np.median(np.diff(xx)))
                if not (25<x0<page.rect.width-110 and x1-x0>100 and abs(x0-xx[0])<max(130,.24*page.rect.width)):continue
                baseline=float(np.median([(w[1]+w[3])/2 for w in seg])-8)
                # y numeric ticks aligned immediately to left of the extrapolated plot origin.
                ticks=[q for q in plot_words if x0-35<(q[0]+q[2])/2<x0-2 and baseline-230<(q[1]+q[3])/2<baseline+9 and 0<=number(q[4])<=1.5]
                for ygroup in _clusters(ticks,lambda w:(w[0]+w[2])/2,8):
                    if len(ygroup)<3:continue
                    ys=np.array([(w[1]+w[3])/2 for w in ygroup]);values=np.array([number(w[4]) for w in ygroup]);
                    if np.ptp(values)<.4 or len(np.unique(values))<3:continue
                    # Robust fit: a neighboring plot's printed zero may share
                    # the same X column. Never let it corrupt the y calibration.
                    from itertools import combinations
                    fits=[]
                    for ia,ib in combinations(range(len(ys)),2):
                        if abs(ys[ia]-ys[ib])<22:continue
                        sy=(values[ib]-values[ia])/(ys[ib]-ys[ia]);by=values[ia]-sy*ys[ia]
                        if sy>=-.001:continue
                        inliers=np.abs(sy*ys+by-values)<.045
                        if inliers.sum()<3:continue
                        err=float(np.median(np.abs(sy*ys[inliers]+by-values[inliers])))
                        fits.append((int(inliers.sum()),float(np.ptp(ys[inliers])),-err,sy,by))
                    if not fits:continue
                    _,_,_,sy,by=max(fits,key=lambda z:z[:3])
                    top=(1.0-by)/sy; bot=(0.0-by)/sy
                    if not(5<top<bot<page.rect.height-10 and bot-top>40 and abs(bot-baseline)<35):continue
                    ylab=any(x0-75<q[0]<x0 and top-35<q[1]<bot+25 and re.search(r'(?i)normalized|retention|PCE',q[4]) for q in labels)
                    timelab=any(x0<q[0]<x1 and baseline<q[1]<baseline+35 and q[4].lower()=='time' for q in words)
                    hours=any(x0<q[0]<x1 and baseline<q[1]<baseline+40 and q[4].strip('()').lower() in ('h','hours','hour') for q in words)
                    if not(ylab and timelab and hours):continue
                    panel=dict(x0=x0,x1=x1,y0=top,y1=bot,xm=m,xb=b,ym=sy,yb=by,xmax=float(yy.max()),n_ticks=len(seg)+len(ygroup))
                    existing=next((z for z in result if abs(panel['x0']-z['x0'])<12 and abs(panel['y0']-z['y0'])<14),None)
                    if existing is None:result.append(panel)
                    elif panel['n_ticks']>existing['n_ticks'] or (panel['n_ticks']==existing['n_ticks'] and panel['x1']>existing['x1']):existing.update(panel)
    return result

def _color_masks(rgb):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    return {
      'red':(cv2.inRange(hsv,(0,90,75),(10,255,255))|cv2.inRange(hsv,(173,90,75),(179,255,255)))>0,
      'orange':cv2.inRange(hsv,(10,88,75),(30,255,255))>0,
      'blue':cv2.inRange(hsv,(90,38,70),(139,255,255))>0,
      'purple':cv2.inRange(hsv,(140,70,65),(172,255,255))>0,
      'green':cv2.inRange(hsv,(35,65,60),(87,255,255))>0}

def _legend(words,panel,masks,scale):
    result={}
    for w in words:
        cx=(w[0]+w[2])/2;cy=(w[1]+w[3])/2
        if not(panel['x0']+.25*(panel['x1']-panel['x0'])<cx<panel['x1'] and panel['y0']<cy<panel['y1']):continue
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9@+/_-]{1,35}',w[4]):continue
        if w[4].lower() in ('time','normalized','pce','device','devices','hours','ambient','under','initial','aged','illumination','controlgroup'):continue
        a=int(max(0,(w[0]-21)*scale));b=int(max(0,(w[0]-2)*scale));c=int(max(0,(cy-4)*scale));d=int(min(next(iter(masks.values())).shape[0],(cy+4)*scale))
        if a>=b or c>=d:continue
        counts={name:int(mask[c:d,a:b].sum()) for name,mask in masks.items()}
        winner=max(counts,key=counts.get)
        if counts[winner]>=5 and winner not in result:result[winner]=w[4]
    return result

def _track(mask,p,scale):
    x0=int((p['x0']+3)*scale); x1=int((p['x1']-4)*scale)
    y0=int((p['y0']-6)*scale); y1=int((p['y1']+2)*scale)
    tracks=[];previous=None
    for xx in range(x0,x1,max(3,int(1.7*scale))):
        crop=mask[max(0,y0):min(mask.shape[0],y1),max(0,xx-2):min(mask.shape[1],xx+3)]
        if crop.size==0:continue
        cnt=crop.sum(axis=1); candidates=np.where(cnt>=2)[0]+y0
        if not len(candidates):continue
        # Restrict strongly to the prior calibrated trajectory, not colored
        # legends, error-band fill, or a different colored stroke.
        if previous is None:
            candidates=candidates[abs(candidates-p['y0']*scale)<max(26,18*scale)]
            if not len(candidates):continue
            chosen=float(np.quantile(candidates,.35))
        else:
            nearby=candidates[abs(candidates-previous)<max(17,12*scale)]
            if not len(nearby):continue
            chosen=float(nearby[np.argmin(abs(nearby-previous))])
        previous=chosen
        t=p['xm']*(xx/scale)+p['xb'];v=p['ym']*(chosen/scale)+p['yb']
        if t>=-5 and -.06<=v<=1.15:tracks.append((round(max(0,float(t)),3),round(float(v),5)))
    if len(tracks)<20:return []
    # Split at discontinuities in measurement coverage. Do not let a later
    # legend swatch masquerade as a continuation of a short-lived device.
    cuts=[0]+[k for k in range(1,len(tracks)) if tracks[k][0]-tracks[k-1][0]>max(23,.04*p['xmax'])]+[len(tracks)]
    segments=[tracks[cuts[k]:cuts[k+1]] for k in range(len(cuts)-1)]
    tracks=max(segments,key=len)
    if len(tracks)<20:return []
    # Trim a terminal annotation collision only after an established measured
    # sequence, without forcing a monotonic ageing profile.
    while len(tracks)>35 and abs(tracks[-1][1]-tracks[-5][1])>.09:
        tracks=tracks[:-1]
    a=np.array(tracks)

    if a[-1,0]-a[0,0]<.18*p['xmax'] or np.median(a[:,1])<.15:return []
    # Remove isolated OCR / symbol crossings; no interpolation or fabricated points.
    keep=[]
    for k,(t,v) in enumerate(tracks):
        med=np.median(a[max(0,k-5):k+6,1])
        if abs(v-med)<.09:keep.append((t,v))
    return keep if len(keep)>=20 else []

def detect(pdf):
    findings=[]
    with fitz.open(pdf) as doc:
        for page in doc:
            if not re.search(r'(?i)normalized\s*PCE|normalized\s*efficiency',page.get_text('text')):continue
            panels=_axes(page)
            if not panels:continue
            s=3;pix=page.get_pixmap(matrix=fitz.Matrix(s,s),alpha=False)
            rgb=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,pix.n)[:,:,:3].copy()
            masks=_color_masks(rgb);words=page.get_text('words')
            for panel in panels:
                names=_legend(words,panel,masks,s)
                for color,label in names.items():
                    pts=_track(masks[color],panel,s)
                    if not pts:continue
                    findings.append(dict(device_label=label,source_file=Path(pdf).name,source_page=page.number+1,color=color,points=pts,status='PRELIMINARY_NATIVE_AXIS_SOURCE_MEASUREMENTS',protocol='ISOS-L_OR_MPP',source_context=page.get_text('text',clip=fitz.Rect(panel['x0'],panel['y0'],panel['x1'],panel['y1']+45))[:500]))
    return findings

def to_rows(traces,doi,title,main_file):
    from vector_figure_stability_first import to_rows as make
    rows=make(traces,doi,title,main_file)
    colors={v['device_label']:v['color'] for v in traces}
    for row in rows:row['stability_legend_color']=colors.get(row.get('device_category'))
    return rows
