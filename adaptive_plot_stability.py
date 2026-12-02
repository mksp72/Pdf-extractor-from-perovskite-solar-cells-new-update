"""Source-independent raster/vector hybrid stability digitizer.

Works from a rendered page, not an expected DOI, page, chemical, label or
stored calibration. Pairs graphical axis borders, OCR tick positions, legend
swatches and the measured colored/grey line. All curves are preliminary.
"""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import cv2
import fitz


def _pix(page,scale=3):
    pix=page.get_pixmap(matrix=fitz.Matrix(scale,scale),alpha=False)
    return np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,pix.n)[:,:,:3].copy()


def _ocr(image,scale):
    try:
        import pytesseract
        d=pytesseract.image_to_data(image,config='--psm 11',output_type=pytesseract.Output.DICT)
        return [dict(text=t.strip(),x=d['left'][i]/scale,y=d['top'][i]/scale,
                     cx=(d['left'][i]+d['width'][i]*.5)/scale,
                     cy=(d['top'][i]+d['height'][i]*.5)/scale,
                     confidence=float(d['conf'][i]))
                for i,t in enumerate(d['text']) if t.strip() and float(d['conf'][i])>=35]
    except (ImportError,RuntimeError,FileNotFoundError,OSError,ValueError):
        return []


def _numeric(token):
    s=str(token).replace('−','-').replace('O','0').replace('o','0').strip('(){}[],:;|}%')
    if not re.fullmatch(r'\d{1,5}(?:\.\d+)?',s):return None
    return float(s)


def _horizontal_axes(rgb,scale):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    dark=np.uint8(gray<115)*255
    kernel=cv2.getStructuringElement(cv2.MORPH_RECT,(int(65*scale),1))
    line=cv2.morphologyEx(dark,cv2.MORPH_OPEN,kernel)
    cont,_=cv2.findContours(line,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    raw=[]
    for c in cont:
        x,y,w,h=cv2.boundingRect(c)
        if w/scale>=95 and h/scale<2.2:
            raw.append((x/scale,y/scale,(x+w)/scale))
    # Require the two horizontal edges of one rectangular, time-series chart.
    panels=[]
    for xb,yb,xe in raw:
        tops=[(xt,yt,xe2) for xt,yt,xe2 in raw
              if 45<yb-yt<225 and abs(xt-xb)<3 and abs(xe2-xe)<4]
        if not tops:continue
        _,yt,_=max(tops,key=lambda t:t[1])
        if any(abs(p[0]-xb)<5 and abs(p[1]-yb)<5 for p in panels):continue
        panels.append((xb,yb,xe,yt))
    return panels


def _tick_calibration(words, x0, x1, yt, yb):
    # Calibration uses printed numerical tick labels (rather than assuming
    # normalized 0..100). Require at least two consistent y-axis ticks.
    nums=[]
    for w in words:
        v=_numeric(w['text'])
        if v is not None:nums.append((w,v))
    y_ticks=[(w['cy'],v) for w,v in nums if x0-36<w['cx']<x0-2 and yt-4<w['cy']<yb+5 and 0<=v<=150]
    if len(y_ticks)<2:return None
    fits=[]
    for i,(ya,va) in enumerate(y_ticks):
        for yy,vb in y_ticks[i+1:]:
            if abs(ya-yy)<15 or abs(va-vb)<15:continue
            m=(vb-va)/(yy-ya); b=va-m*ya
            if m>=-.08 or m<=-4:continue
            err=np.array([abs(m*y+b-v) for y,v in y_ticks]);inliers=err<5
            if inliers.sum()>=2:
                fits.append((int(inliers.sum()),-float(np.median(err[inliers])),m,b))
    if not fits:return None
    _,_,ym,yb0=max(fits,key=lambda z:z[:2])
    # x-axis tick values are positive ages in hours. Find a robust scale
    # with tick labels below the actual plotted baseline.
    x_ticks=[(w['cx'],v) for w,v in nums if x0-10<w['cx']<x1+15 and yb+2<w['cy']<yb+23 and 0<=v<=100000]
    xfits=[]
    for i,(xa,va) in enumerate(x_ticks):
        for xx,vb in x_ticks[i+1:]:
            if xx-xa<20 or vb<=va:continue
            m=(vb-va)/(xx-xa);b=va-m*xa
            if not (1<m<2000):continue
            err=np.array([abs(m*x+b-v) for x,v in x_ticks]);tol=max(15,.06*max(v for _,v in x_ticks))
            ok=err<tol
            xfits.append((int(ok.sum()),-float(np.median(err[ok])),m,b))
    if not xfits:return None
    _,_,xm,xb0=max(xfits,key=lambda z:z[:2])
    if abs(xm*x0+xb0)>max(110,.12*xm*(x1-x0)):return None
    if ym*yt+yb0<80 or ym*yb+yb0>15:return None
    return xm,xb0,ym,yb0


def _swatch(rgb,x,y,scale):
    a=max(0,int((x-23)*scale));b=max(a+1,int((x-3)*scale))
    u=max(0,int((y-2.5)*scale));v=min(rgb.shape[0],int((y+2.5)*scale))
    crop=rgb[u:v,a:b].reshape(-1,3).astype(float)
    if not len(crop):return None
    r,g,bl=crop.T
    masks={
        'orange':(r>170)&(g>90)&(g<230)&(bl<140)&(r>g*1.10),
        'green':(g>95)&(g>r*1.24)&(g>bl*1.13),
        'blue':(bl>105)&(bl>r*1.2)&(bl>g*1.06),
        'red':(r>115)&(r>g*1.3)&(r>bl*1.25),
        'purple':(r>100)&(bl>100)&(r>g*1.25)&(bl>g*1.25),
        'gray':(r>90)&(r<200)&(abs(r-g)<15)&(abs(r-bl)<15),
    }
    counts={key:int(mask.sum()) for key,mask in masks.items()}
    color=max(counts,key=counts.get)
    return color if counts[color]>=max(5,round(scale*scale*.8)) else None


def _mask(rgb,color):
    a=rgb.astype(np.int16);r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
    if color=='orange':return (r>170)&(g>90)&(g<230)&(b<150)&(r>g*1.10)
    if color=='green':return (g>95)&(g>r*1.24)&(g>b*1.13)
    if color=='blue':return (b>105)&(b>r*1.2)&(b>g*1.06)
    if color=='red':return (r>115)&(r>g*1.3)&(r>b*1.25)
    if color=='purple':return (r>100)&(b>100)&(r>g*1.25)&(b>g*1.25)
    return (r>90)&(r<205)&(abs(r-g)<16)&(abs(r-b)<16)


def _trace(rgb,box,cal,color,scale):
    x0,bot,x1,top=box;xm,xb,ym,yb=cal
    mask=_mask(rgb,color)
    points=[];last=None
    for xx in np.arange(int((x0+3)*scale),int((x1-3)*scale),max(3,int(1.4*scale))):
        # Sampling across a 5-pixel horizontal strip stabilizes colored dot
        # clouds, shaded ranges and isolated errorbar arms.
        crop=mask[max(0,int((top+2)*scale)):min(mask.shape[0],int((bot-3)*scale)),xx-2:xx+3]
        if crop.size==0:continue
        counts=crop.sum(axis=1); yy=np.where(counts>=2)[0]+int((top+2)*scale)
        if len(yy)==0:continue
        if last is None:
            expected=(100-yb)/ym*scale
            yy=yy[abs(yy-expected)<max(13*scale,20)]
            if len(yy)==0:continue
            chosen=float(np.median(yy))
        else:
            nearby=yy[abs(yy-last)<max(7*scale,12)]
            if len(nearby)==0:continue
            # Median of a local vertical fluctuation distribution; tracks the
            # central tendency, not upper/lower errorbar or gray shading edge.
            chosen=float(np.median(nearby))
        last=chosen
        t=xm*xx/scale+xb;ret=ym*chosen/scale+yb
        if t>=-10 and -5<=ret<=125:points.append((round(max(0,t),3),round(ret,4)))
    if len(points)<15:return []
    # avoid accidental annotation/legend tails and verify time coverage.
    p=np.asarray(points)
    if p[-1,0]-p[0,0]<.22*xm*(x1-x0):return []
    # Single spike rejection. Do not force monotonicity.
    accepted=[]
    for i,(t,ret) in enumerate(points):
        mid=np.median(p[max(0,i-5):i+6,1])
        if abs(ret-mid)<9:accepted.append((t,ret))
    return accepted if len(accepted)>=15 else []


def detect(pdf, supplementary=()):
    """Return measured, clearly identified provisional stability traces."""
    found=[]; audit=[]
    with fitz.open(pdf) as doc:
        for page in doc:
            text=page.get_text('text')
            if not re.search(r'(?i)stability|MPP|aging|ageing|retention|normalized\s+PCE',text):continue
            s=3; rgb=_pix(page,s); boxes=_horizontal_axes(rgb,s)
            if not boxes:continue
            words=_ocr(rgb,s)
            if not words:continue
            for box in boxes:
                x0,bot,x1,top=box
                nearby=[w for w in words if x0-30<w['cx']<x1+18 and top-5<w['cy']<bot+34]
                # A time coordinate in h/hours near the same baseline is essential.
                timewords=[w for w in nearby if w['text'].lower()=='time' and bot+5<w['cy']<bot+34]
                hourwords=[w for w in nearby if w['text'].strip('()').lower() in ('h','hour','hours') and bot+5<w['cy']<bot+35]
                if not(timewords and hourwords):continue
                cal=_tick_calibration(nearby,x0,x1,top,bot)
                if cal is None:continue
                names={}
                # Extract legend labels as observed; no known-name allowlist.
                for w in nearby:
                    label=w['text'].strip()
                    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9@+/_-]{1,32}',label):continue
                    if label.lower() in ('time','initial','pce','under','continuous','illumination','atmosphere','normalized','hours','forward','reverse','with','without','sun','in','and','ageing','aging'):continue
                    if not (x0+7<w['x']<x1-6 and top+14<w['cy']<bot-8):continue
                    color=_swatch(rgb,w['x'],w['cy'],s)
                    if color and color not in names:names[color]=label
                for color,label in names.items():
                    p=_trace(rgb,box,cal,color,s)
                    if not p:continue
                    found.append(dict(device_label=label,points=p,source_page=page.number+1,
                                      source_file=Path(pdf).name,color=color,
                                      plot_bounds=[round(x0,2),round(top,2),round(x1,2),round(bot,2)],
                                      status='PRELIMINARY_RENDERED_AXIS_MEDIAN_TRACE',
                                      protocol=('ISOS-L_OR_MPP' if any(w['text'].lower() in ('illumination','sun') for w in nearby if x0<w['x']<x1 and top<w['cy']<bot) else 'ISOS-D_OR_STORAGE'),
                                      source_context=text[:800]))
                    audit.append(dict(source_page=page.number+1,device_label=label,color=color,
                                      point_count=len(p),first=p[0],last=p[-1]))
    return found,audit


def to_rows(traces,doi,title,main_file):
    from vector_figure_stability_first import to_rows as base
    scaled=[dict(t,points=[(a,b/100.0) for a,b in t['points']]) for t in traces]
    rows=base(scaled,doi,title,main_file)
    colors={v['device_label']:v['color'] for v in traces}
    for row in rows:
        row['stability_legend_color']=colors.get(row.get('device_category'))
        import json
        studies=json.loads(row['stability_data_json'])
        operational=[z for z in studies if z.get('protocol')=='ISOS-L_OR_MPP']
        if operational:
            best=max(operational,key=lambda z:z['t_end_h'])
            row['primary_stability_figure']=best['figure']
            row['primary_stability_protocol']=best['protocol']
            row['primary_stability_conditions']=best['conditions']
            row['final_retention_pct']=best['retention_last_pct']
            row['final_aging_time_h']=best['t_end_h']
            row['stability_endpoint']=str((round(best['retention_last_pct'],2),round(best['t_end_h'],2)))
    return rows
