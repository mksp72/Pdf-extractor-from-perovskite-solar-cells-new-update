"""Page-local OCR fallback for compact adjacent J-V panels.

Publication-independent: voltage-axis geometry, current tick calibration, measured
curve continuity, and caption/inline device identity are required.  Separately
records black reverse and colored forward curves when actually distinguishable.
Does not presume one paper's plotted numbers, legend names, or figure indices.
"""
from __future__ import annotations
import re, math, json
import numpy as np
import cv2
import fitz
from pathlib import Path
from source_jv_panel_recovery import _x_calibration, _safe_physics
from raster_jv_measurement_recovery import _irradiance


def _numeric_y(raw):
    """Candidate y ticks; repair stray OCR non-numeric line artifacts cautiously."""
    s=str(raw).strip().replace('−','-')
    m=re.fullmatch(r'[^\d]{0,2}([-+]?\d+(?:\.\d+)?)[^\d]{0,2}',s)
    if not m:return None
    try:return float(m.group(1))
    except ValueError:return None


def _ocr_near_voltage(page, label, zoom=5):
    import pytesseract
    x,y,X,Y=label[:4];cx=(x+X)/2
    region=fitz.Rect(max(0,cx-.16*page.rect.width),
         max(0,y-.15*page.rect.height),
         min(page.rect.width,cx+.16*page.rect.width),
         min(page.rect.height,Y+.025*page.rect.height))
    pix=page.get_pixmap(matrix=fitz.Matrix(zoom,zoom),clip=region,alpha=False)
    ar=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,pix.n)
    d=pytesseract.image_to_data(ar[:,:,:3],config='--psm 11',output_type=pytesseract.Output.DICT)
    result=[]
    for i,t in enumerate(d['text']):
        if not str(t).strip():continue
        a=region.x0+d['left'][i]/zoom;b=region.y0+d['top'][i]/zoom
        c=a+d['width'][i]/zoom;e=b+d['height'][i]/zoom
        result.append((a,b,c,e,str(t)))
    return result


def _fit_ocr_voltage(ticks):
    """Robust calibration from decimal OCR anchors plus integer-style missed dots."""
    from itertools import combinations
    if len(ticks)<3:return None
    options=[]
    for x,y,v,t in ticks:
        cand=[v]
        if '.' not in t and re.fullmatch(r'[-+]?\d+',t):
            cand.extend([v/10.,v/100.])
        options.append((x,y,t,list(dict.fromkeys(cand))))
    hypotheses=[]
    for i,j in combinations(range(len(options)),2):
        a,b=options[i],options[j]
        if abs(a[0]-b[0])<8:continue
        for va in a[3]:
            for vb in b[3]:
                slope=(vb-va)/(b[0]-a[0]); intercept=va-slope*a[0]
                if slope<=0:continue
                inliers=[]
                for x,y,t,choices in options:
                    vv=min(choices,key=lambda v:abs(v-(slope*x+intercept)))
                    if abs(vv-(slope*x+intercept))<max(.034,2.0*abs(slope)):
                        inliers.append((x,vv,t))
                if len(inliers)<4:continue
                xx=np.array([v[0] for v in inliers]); yy=np.array([v[1] for v in inliers])
                if len(set(np.round(yy,4)))<4:continue
                aa,bb=np.polyfit(xx,yy,1)
                if aa<=0:continue
                median=float(np.median(np.abs(aa*xx+bb-yy)))
                decimals=sum('.' in t and abs(val-float(t))<.05 for x,val,t in inliers if re.fullmatch(r'[-+]?\d+\.\d+',t))
                if decimals<2:continue
                hypotheses.append(((len(inliers),decimals,-median),float(aa),float(bb),inliers))
    if not hypotheses:return None
    _,a,b,ticks=max(hypotheses,key=lambda z:z[0]);return a,b,ticks


def _detect_axis(page,wordlist,label):
    x,y,X,Y=label[:4];cx=(x+X)/2;cy=y
    # OCR tick labels often lose periods; use measured spacing and surviving
    # decimal anchors to select a self-consistent mapping.
    cand=[]
    for w in wordlist:
        xx=(w[0]+w[2])/2;yy=(w[1]+w[3])/2
        if not(cy-24<yy<cy-1.5 and abs(xx-cx)<.13*page.rect.width):continue
        t=str(w[4]).strip(' :()[];\"\'')
        try:v=float(t)
        except ValueError:continue
        cand.append((xx,yy,v,t))
    if len(cand)<3:return None,'X_TICKS_MISSING'
    xfit=_fit_ocr_voltage(cand)
    if not xfit:return None,'X_TICKS_UNCALIBRATED'
    sx,ix,xt=xfit;zero=-ix/sx
    xhi=max(z[0] for z in xt)
    # Y tick column just left of voltage-zero line.  Use any consistent two
    # ticks PLUS an observed plausible location for the J=0 baseline.
    yt=[]
    for w in wordlist:
        xx=(w[0]+w[2])/2;yy=(w[1]+w[3])/2
        if not(zero-.07*page.rect.width<xx<zero-.005*page.rect.width and
               cy-.17*page.rect.height<yy<cy-24):continue
        v=_numeric_y(w[4])
        if v is not None:
            yt.append((xx,yy,v,str(w[4])))
            raw=str(w[4])
            # An axis gridline may be appended as a final OCR digit (e.g.
            # '204' for '20'); keep both candidates until calibrated.
            if re.search(r'\d{3}[^\d]*$',raw) and raw.lstrip('+-').strip('£').rstrip(')')[-1:] in ('4','7'):
                v2=v/10.
                if v2>0:yt.append((xx,yy,v2,raw+':GRID_SUFFIX_CANDIDATE'))
    yt=sorted(yt,key=lambda p:p[1]); fits=[]
    for i in range(len(yt)):
        for j in range(i+1,len(yt)):
            a,b=yt[i],yt[j]
            dy=b[1]-a[1]
            if dy<.016*page.rect.height or a[2]<=b[2]:continue
            sy=(b[2]-a[2])/dy;iy=a[2]-sy*a[1]
            yzero=-iy/sy
            # The zero-current line should be between the last numeric tick
            # and x-axis ticks, independent of the device's Jsc magnitude.
            if not cy-48<yzero<cy-5:continue
            top=min(a[1],b[1])-.015*page.rect.height
            if top<0:continue
            count=len({round(p[1],1) for p in yt if abs(sy*p[1]+iy-p[2])<max(.6,abs(sy)*3.)})
            if count<2:continue
            fits.append(((count, int(abs(a[2])<=60 and abs(b[2])<=60),dy,-abs(yzero-(cy-25))),float(sy),float(iy),yzero,top,(a,b)))
    if not fits:return None,'Y_TICKS_UNCALIBRATED'
    _,sy,iy,yzero,top,pair=max(fits,key=lambda z:z[0])
    if zero>=xhi or xhi-zero<.07*page.rect.width:return None,'BAD_PLOT_GEOMETRY'
    return dict(xmin=max(0,zero),xmax=min(page.rect.width,xhi+4),
                ytop=top,ybottom=yzero+3, x_slope=sx,x_intercept=ix,
                y_slope=sy,y_intercept=iy, x_tick_count=len(xt),y_tick_count=len(yt),
                y_calibration_pair=[(round(q[1],1),q[2]) for q in pair]),'CALIBRATED'


def _scan_red(hsv,ax,z):
    a=max(0,round(ax['xmin']*z));b=min(hsv.shape[1],round(ax['xmax']*z))
    c=max(0,round(ax['ytop']*z));d=min(hsv.shape[0],round(ax['ybottom']*z))
    patch=hsv[c:d,a:b]
    if patch.size==0:return None,'EMPTY_PANEL'
    hue,sat,val=cv2.split(patch)
    red=(((hue<12)|(hue>168))&(sat>55)&(val>70)).astype(np.uint8)
    # Trace is smooth; ignore tick glyphs/legend by requiring local continuity.
    positions=[];prev=None
    for i in range(red.shape[1]):
        ys=np.flatnonzero(red[:,i])
        if not len(ys):continue
        if prev is None:
            target=np.percentile(ys,22)
        else:target=prev
        chosen=(float(np.percentile(ys,92)) if i>.86*red.shape[1] else float(ys[np.argmin(abs(ys-target))]))
        if prev is not None and abs(chosen-prev)>max(6,red.shape[0]*.11):continue
        if chosen<4:continue
        positions.append((i,float(chosen)));prev=chosen
    if len(positions)<40 or np.ptp([p[0] for p in positions])<.7*(b-a):
        return None,'RED_TRACE_INCOMPLETE'
    return _scale_trace(positions,a,c,z,ax),'TRACE_FOUND'


def _scan_black(hsv,ax,z,red_trace):
    """Detect a separately observable dark stroke; never clone red values."""
    a=max(0,round(ax['xmin']*z));b=min(hsv.shape[1],round(ax['xmax']*z))
    c=max(0,round(ax['ytop']*z));d=min(hsv.shape[0],round(ax['ybottom']*z))
    patch=hsv[c:d,a:b]
    if patch.size==0:return None,'EMPTY_PANEL'
    hh,ss,vv=cv2.split(patch)
    dark=(vv<105)&(ss<115)
    # Exclude axis column and J=0 line; excludes most legends via red-path
    # proximity, so the black curve must persist near measured red trajectory.
    if red_trace is None:return None,'FORWARD_GUIDE_MISSING'
    vr,jr=red_trace
    rowpos=[];usable=0
    for x in range(max(8,round(.04*(b-a))),min(b-a-5,round(.98*(b-a)))):
        V=(a+x)/z*ax['x_slope']+ax['x_intercept']
        if V<vr[0] or V>vr[-1]:continue
        yr=float(np.interp(V,vr,jr))
        target=(yr-ax['y_intercept'])/ax['y_slope']*z-c
        yy=np.arange(max(5,int(target-8*z)),min(d-c-7,int(target+8*z)))
        if not len(yy):continue
        # Preserve dark pixels close to forward curve but not black axis
        # horizontal/vertical lines or printed legend shapes.
        valid=yy[dark[yy,x]]
        if not len(valid):continue
        # prefer a connected stroke close to forward trajectory, not OCR text
        chosen=float(valid[np.argmin(abs(valid-target))])
        rowpos.append((x,chosen));usable+=1
    if len(rowpos)<50 or np.ptp([q[0] for q in rowpos])<.66*(b-a):
        return None,'BLACK_REVERSE_NOT_SEPARABLE'
    # Compare to red in pixels: a complete overlapping line is not evidence
    # of a separate reverse scan (the black pixels may be outline/antialiasing).
    vv2,jj2=_scale_trace(rowpos,a,c,z,ax)
    diffs=[]
    for v,j in zip(vv2,jj2):
        if vr[0]<=v<=vr[-1]:diffs.append(abs(j-np.interp(v,vr,jr)))
    resolution=abs(ax['y_slope'])/z
    if not diffs or np.percentile(diffs,60)<1.5*resolution:
        return None,'BLACK_REVERSE_OVERLAPS_FORWARD_WITHIN_PIXEL_RESOLUTION'
    return (vv2,jj2),'TRACE_FOUND'


def _scale_trace(positions,a,c,z,ax):
    xp=np.array([t[0] for t in positions],float);yp=np.array([t[1] for t in positions],float)
    v=((xp+a)/z)*ax['x_slope']+ax['x_intercept']
    j=((yp+c)/z)*ax['y_slope']+ax['y_intercept']
    order=np.argsort(v)
    return v[order],j[order]


def recover_page(page, rgb, source_text='', wordlist=None, zoom=4):
    """Return per-panel candidates and decisions; never assign device category."""
    import pytesseract
    words=list(wordlist or [])
    labels=[w for w in words if re.fullmatch(r'voltage',str(w[4]).strip(' .():;'),re.I)]
    unique=[]
    for w in sorted(labels,key=lambda v:(v[1],v[0])):
        if not any(abs(w[0]-a[0])<5 and abs(w[1]-a[1])<5 for a in unique):unique.append(w)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    output=[]
    for label in unique:
        rec=dict(axis_label_center=round((label[0]+label[2])/2,2),source_page=page.number+1,
                 status='UNPROCESSED',traces={})
        try:
            local=_ocr_near_voltage(page,label)
            ax,why=_detect_axis(page,local,label)
            rec['status']=why
            if not ax:output.append(rec);continue
            rec['axes']=ax
            red,redstatus=_scan_red(hsv,ax,zoom)
            rec['forward_status']=redstatus
            if red is not None:
                forward,st=_safe_physics(*red,_irradiance({},source_text)[0])
                rec['forward_status']=st if forward is None else 'PHYSICS_ESTIMATED'
                if forward:rec['traces']['forward']=forward
            black,bstatus=_scan_black(hsv,ax,zoom,red)
            rec['reverse_status']=bstatus
            if black is not None:
                reverse,st=_safe_physics(*black,_irradiance({},source_text)[0])
                rec['reverse_status']=st if reverse is None else 'PHYSICS_ESTIMATED'
                if reverse:rec['traces']['reverse']=reverse
            # Local in-graph labels only. Do not infer device name from legends
            # such as Reverse/Forward or an unrelated paragraph.
            xl=ax['xmin'];xh=ax['xmax'];yl=ax['ytop'];yh=ax['ybottom']
            inner=[w for w in local if xl-.015*(xh-xl)<w[0]<xh and yl<w[1]<min(page.rect.height, yh+.025*page.rect.height)
                   and not re.search(r'(?i)reverse|forward|voltage|current|density',str(w[4]))]
            # Keep all names for context linker, but do not assign automatically.
            rec['local_text']=[str(w[4]) for w in inner if re.search(r'[A-Za-z]',str(w[4]))][:20]
            rec['status']='PANEL_READ' if rec['traces'] else 'PANEL_AXES_ONLY'
        except Exception as ex:
            rec['status']='PANEL_EXCEPTION';rec['reason']=f'{type(ex).__name__}: {ex}'
        output.append(rec)
    return output
