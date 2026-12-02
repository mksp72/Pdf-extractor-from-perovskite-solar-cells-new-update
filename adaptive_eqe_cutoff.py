"""Source-neutral numerical red-edge extraction from EQE/IPCE figure panels.

Calibrates both axes from OCR-labelled ticks, checks a steep falling edge,
and reports its long-wavelength 50%-response crossing. The result is an
approximation labelled figure-derived, not a reported Tauc gap.
"""
from __future__ import annotations
from difflib import SequenceMatcher
from pathlib import Path
import re
import numpy as np
import fitz
from adaptive_plot_stability import _pix,_ocr,_horizontal_axes,_numeric,_mask,_swatch

def _fit_ticks(arr,sign):
    fits=[]
    for i,(a,v) in enumerate(arr):
        for b,w in arr[i+1:]:
            if abs(a-b)<12 or abs(v-w)<10:continue
            m=(w-v)/(b-a); off=v-m*a
            if sign*m<=0:continue
            err=np.array([abs(m*x+off-y) for x,y in arr])
            tol=max(3,.01*max(y for x,y in arr))
            inside=err<=tol
            if inside.sum()>=3:fits.append((int(inside.sum()),-float(np.median(err[inside])),m,off))
    return max(fits,key=lambda z:z[:2])[2:] if fits else None

def _calibrate(words,x0,x1,top,bot):
    numeric=[(w,_numeric(w['text'])) for w in words]
    xt=[(w['cx'],v) for w,v in numeric if v is not None and 200<=v<=3000 and x0-10<w['cx']<x1+14 and bot+3<w['cy']<bot+22]
    yt=[(w['cy'],v) for w,v in numeric if v is not None and 0<=v<=110 and x0-36<w['cx']<x0-2 and top-4<w['cy']<bot+5]
    if len(xt)<3 or len(yt)<3:return None
    xfit=_fit_ticks(xt,1);yfit=_fit_ticks(yt,-1)
    if not xfit or not yfit:return None
    xm,xb=xfit;ym,yb=yfit
    if not(200<xm*x0+xb<1500 and 300<xm*x1+xb<3000):return None
    if abs((ym*top+yb)-100)>15 or abs(ym*bot+yb)>15:return None
    return xm,xb,ym,yb

def _crossing(mask,xleft,xright,ypix,scale):
    if ypix-7<0 or ypix+7>=mask.shape[0]:return None
    z=mask[ypix-7:ypix+7,xleft:xright]
    density=z.sum(axis=0)
    inds=np.flatnonzero(density>=2)
    if len(inds)<2:return None
    gaps=np.where(np.diff(inds)>3)[0]
    start=np.r_[0,gaps+1];end=np.r_[gaps,len(inds)-1]
    groups=[inds[a:b+1] for a,b in zip(start,end) if len(inds[a:b+1])>=2]
    return sorted([float(np.median(g)+xleft)/scale for g in groups]) if groups else None

def detect(pdf):
    candidates=[]
    with fitz.open(pdf) as doc:
        for page in doc:
            text=page.get_text('text')
            if not re.search(r'(?i)\b(?:EQE|IPCE|external quantum efficiency|incident photon)',text):continue
            s=3;rgb=_pix(page,s);words=_ocr(rgb,s)
            for x0,bot,x1,top in _horizontal_axes(rgb,s):
                local=[w for w in words if x0-42<w['cx']<x1+36 and top-8<w['cy']<bot+40]
                has_nm=any('nm' in w['text'].lower() for w in local if bot+4<w['cy']<bot+36)
                has_wave=any(SequenceMatcher(None,w['text'].lower().strip(), 'wavelength').ratio()>.65 for w in local if bot+4<w['cy']<bot+36)
                if not(has_nm and has_wave):continue
                cal=_calibrate(local,x0,x1,top,bot)
                if not cal:continue
                xm,xb,ym,yb=cal
                names={}
                for w in local:
                    t=w['text']
                    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9@+/_-]{1,35}',t):continue
                    if not(x0+8<w['x']<x1-6 and top+15<w['cy']<bot-3):continue
                    color=_swatch(rgb,w['x'],w['cy'],s)
                    if color and color not in names:names[color]=t
                for color,name in names.items():
                    mask=_mask(rgb,color)
                    left=int((x1-.40*(x1-x0))*s);right=int((x1-5)*s)
                    edges={}
                    for level in (70,50,30):
                        yp=int(((level-yb)/ym)*s)
                        crossings=_crossing(mask,left,right,yp,s)
                        if crossings:edges[level]=crossings
                    if not(70 in edges and 50 in edges):continue
                    # A sharp long-wavelength descending edge crosses 70%,
                    # then 50%; the 30% segment can become hidden beneath
                    # another curve and is supporting, not mandatory evidence.
                    triple=None
                    for x50 in edges[50]:
                        prev=[x for x in edges[70] if x<x50 and .7<x50-x<.14*(x1-x0)]
                        if not prev:continue
                        nxt=[x for x in edges.get(30,[]) if x>x50 and x-x50<.14*(x1-x0)]
                        triple=(max(prev),x50,min(nxt) if nxt else None)
                    if triple is None:continue
                    wavelength=xm*triple[1]+xb
                    if not(300<wavelength<1800):continue
                    candidates.append(dict(device_label=name,bandgap_ev=round(1239.841984/wavelength,4),
                                           lambda_50_nm=round(wavelength,2),color=color,
                                           source_page=page.number+1,source_file=Path(pdf).name,
                                           status='SOURCE_EQE_RENDERED_50PCT_RED_EDGE_REVIEW',
                                           edge_pixels=[round(x,2) if x is not None else None for x in triple]))
    return candidates

def apply(rows,pdf):
    from source_category_reconcile import canonical
    results=detect(pdf)
    n=0
    for row in rows:
        if row.get('bandgap_ev') not in (None,''):continue
        matches=[z for z in results if canonical(z['device_label'])==canonical(row.get('device_category'))]
        if len(matches)!=1:continue
        z=matches[0]
        row['bandgap_ev']=z['bandgap_ev'];row['bandgap_method']='GRAPHICAL_EQE_50PCT_RED_EDGE_PRELIMINARY'
        row['bandgap_source']=f"{z['source_file']}:p{z['source_page']}"
        row['eqe_lambda_half_nm']=z['lambda_50_nm']
        n+=1
    return n,results
