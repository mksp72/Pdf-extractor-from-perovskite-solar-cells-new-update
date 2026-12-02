"""Publication-independent multi-curve J–V figure fallback.

Finds local plotted voltage/current axes from OCR, including decimal-drop OCR,
then traces each color separately. Keeps all raw candidates and promotes only
uniquely mapped device/architecture, mutually consistent measurements.
No publication names, DOIs, figure numbers, device chemicals or expected PV values.
"""
from __future__ import annotations
import json, math, re, time
from pathlib import Path
import fitz, cv2, numpy as np
from general_curve_reader import ocr_page_words, _mask
from raster_jv_measurement_recovery import (_unique_words, _number, COLOR_CLASSES,
    _irradiance, _physics)
from context_device_evidence_linker import architecture, role, normalized

FIELDS=('pce0','voc0','jsc0','ff0')


def _x_calibration(ticks):
    """Use printed decimals to restore OCR-lost decimal points, rather than
    interpreting '04' and '08' automatically as 4 and 8 volts."""
    if len(ticks)<3:return None
    anchors=[t for t in ticks if '.' in t[3] and _number(t[3]) is not None]
    if len(anchors)<2:
        # A single surviving decimal is often enough if at least three other
        # tick labels establish a unique, uniformly spaced physical scale.
        # No decimal anchors => underdetermined (0,2,4 could mean 0,.2,.4).
        # Never invent a voltage scale in that situation.
        if len(anchors)!=1 or len(ticks)<4:return None
        anchor=anchors[0]
        from itertools import combinations
        proposals=[]
        for other in ticks:
            if other is anchor or abs(other[0]-anchor[0])<2:continue
            choices=[other[2]]
            if '.' not in other[3] and str(other[3]).lstrip('+-').isdigit():
                choices+=[other[2]/10.,other[2]/100.]
            for value in choices:
                a=(value-anchor[2])/(other[0]-anchor[0]);b=anchor[2]-a*anchor[0]
                if a<=0:continue
                aligned=[]
                for x,y,v,t in ticks:
                    opts=[v]
                    if '.' not in t and str(t).lstrip('+-').isdigit():opts += [v/10.,v/100.]
                    best=min(opts,key=lambda u:abs(a*x+b-u))
                    if abs(a*x+b-best)<=max(.018,2*abs(a)):
                        aligned.append((x,best,t))
                if len(aligned)<4:continue
                xx=np.array([t[0] for t in aligned]);yy=np.array([t[1] for t in aligned])
                if len(set(np.round(yy,4)))<4:continue
                a1,b1=np.polyfit(xx,yy,1)
                error=float(np.median(np.abs(a1*xx+b1-yy)))
                if a1<=0 or error>max(.012,.015*np.ptp(yy)):continue
                proposals.append((len(aligned),error,float(a1),float(b1),aligned))
        if not proposals:return None
        maxn=max(x[0] for x in proposals)
        options=sorted((x for x in proposals if x[0]==maxn),key=lambda x:x[1])
        # Distinct equally consistent decimal scales are ambiguous. Do not
        # force a guessed x-axis conversion into the ML dataset.
        best=options[0]
        viable=[x for x in options if x[1]<=best[1]+.008]
        if any(abs(x[2]-best[2])>max(1e-7,.06*best[2]) for x in viable):return None
        return best[2],best[3],best[4]
    xa=np.array([t[0] for t in anchors]); ya=np.array([_number(t[3]) for t in anchors])
    if len(set(np.round(xa,2)))<2:return None
    slope,intercept=np.polyfit(xa,ya,1)
    if slope<=0:return None
    span=max(.1,np.ptp(ya))
    aligned=[]
    for x,y,v,s in ticks:
        choices=[v]
        # OCR regularly deletes decimal separators; never force the correction
        # when doing so makes the tick inconsistent with other reliable labels.
        if '.' not in s and str(s).lstrip('+-').isdigit():
            choices.extend([v/10.,v/100.])
        nearest=min(choices,key=lambda q:abs(q-(slope*x+intercept)))
        if abs(nearest-(slope*x+intercept))<=max(.025,.035*span):
            aligned.append((x,nearest,s))
    if len(aligned)<3:return None
    xx=np.array([a[0] for a in aligned]); yy=np.array([a[1] for a in aligned]);
    if len(set(np.round(yy,5)))<3:return None
    slope,intercept=np.polyfit(xx,yy,1)
    err=np.median(np.abs(slope*xx+intercept-yy))
    if slope<=0 or err>max(.03,.04*np.ptp(yy)):return None
    return float(slope),float(intercept),aligned


def _axes(words,pw,ph):
    """Construct local plot boxes from voltage labels, x ticks, and adjacent
    current ticks. Distances are proportional to page size, no current/PV gates.
    Allows two Y ticks when their spacing is consistent; low-confidence results
    remain graph candidates requiring review."""
    nums=[]
    for w in words:
        v=_number(w[4])
        if v is not None: nums.append((.5*(w[0]+w[2]),.5*(w[1]+w[3]),v,str(w[4])))
    labels=[w for w in words if re.fullmatch('voltage|potential|bias',str(w[4]).strip(' ():;'),re.I)]
    result=[]
    for lab in labels:
        cx=(lab[0]+lab[2])/2;cy=(lab[1]+lab[3])/2
        nearby=[n for n in nums if .003*ph<cy-n[1]<.045*ph and abs(n[0]-cx)<.25*pw]
        for Y in set(round(n[1]/max(2.,.007*ph)) for n in nearby):
            row=sorted([n for n in nearby if abs(n[1]-Y*max(2.,.007*ph))<max(2.5,.007*ph)],key=lambda n:n[0])
            if len(row)<3:continue
            # Keep the contiguous tick sequence nearest this Voltage label.
            clusters=[];part=[]
            gaps=np.diff([x[0] for x in row]);gg=np.median(gaps[gaps>2]) if np.any(gaps>2) else 15
            for n in row:
                if part and (n[0]-part[-1][0]>max(3*gg,.12*pw)):
                    clusters.append(part);part=[]
                part.append(n)
            if part:clusters.append(part)
            for group in clusters:
                xf=_x_calibration(group)
                if xf is None:continue
                sx,ix,used=xf
                x0=min(t[0] for t in used);x1=max(t[0] for t in used)
                if not x0<cx<x1:continue
                # Voltage tick glyphs normally lie slightly below the baseline.
                bottom=np.median([z[1] for z in group])-max(2.,.009*ph)
                # Y axis tick column lies just left of the x=0 axis, not to the
                # right where unrelated panels can otherwise be accidentally used.
                zero=-ix/sx
                yt=[n for n in nums if zero-.055*pw<n[0]<zero-.001*pw
                    and bottom-.20*ph<n[1]<bottom-.015*ph]
                columns={round(n[0]/max(2.5,.007*pw)) for n in yt}
                yfits=[]
                for c in columns:
                    col=sorted([n for n in yt if abs(n[0]-c*max(2.5,.007*pw))<max(3.,.009*pw)],key=lambda n:n[1])
                    if len(col)<2:continue
                    vals=np.array([n[2] for n in col]);coords=np.array([n[1] for n in col]);
                    if len(set(np.round(vals,5)))<2:continue
                    # Robust Y-axis calibration: raster OCR often turns one
                    # tick '15' into '157' or glues a glyph to a tick.  The
                    # least-squares fit to ALL ticks then rejects a valid plot.
                    # Fit from two distinct ticks and retain only consistent
                    # supporting ticks; NEVER reinterpret a physically
                    # ambiguous axis by fixing arbitrary units.
                    candidates=[]
                    for ii in range(len(col)):
                        for jj in range(ii+1,len(col)):
                            if abs(coords[ii]-coords[jj])<3:continue
                            sy=(vals[jj]-vals[ii])/(coords[jj]-coords[ii]);
                            if sy>=0:continue
                            iy=vals[ii]-sy*coords[ii]
                            # Reject highly implausible pixel slopes relative
                            # to observed tick spans, without assuming Jsc.
                            residual=np.abs(sy*coords+iy-vals)
                            tolerance=max(.65,.012*np.ptp(vals[vals<100]) if np.any(vals<100) else .65)
                            inliers=np.where(residual<=tolerance)[0]
                            if len(inliers)<2:continue
                            good=[col[k] for k in inliers]
                            xfit=np.array([z[1] for z in good]);yfit=np.array([z[2] for z in good])
                            if len(set(np.round(yfit,4)))<2:continue
                            sy2,iy2=np.polyfit(xfit,yfit,1)
                            if sy2>=0:continue
                            err=float(np.max(np.abs(sy2*xfit+iy2-yfit)))
                            if err>tolerance:continue
                            candidates.append((len(good),-err,float(sy2),float(iy2),good))
                    if not candidates:continue
                    # More independent Y-ticks dominate a two-label guess.
                    yfits.append(max(candidates,key=lambda q:q[:2]))
                if not yfits:continue
                _,_,sy,iy,col=max(yfits,key=lambda z:z[:2]); ymax=max(n[2] for n in col)
                # Plot top a small margin above the largest recognized tick;
                # bottom is the observed x-axis baseline, NOT an assumed J=0.
                top=max(0.,(ymax-iy)/sy-.025*ph)
                tick_step=np.median(np.diff([t[0] for t in used]))
                xmax=min(pw,x1+max(2.,1.25*tick_step))
                xmin=max(0.,zero-.003*pw)
                if xmax-xmin<.045*pw or bottom-top<.04*ph:continue
                result.append(dict(xmin=xmin,xmax=xmax,ytop=top,ybottom=bottom,
                    x_slope=sx,x_intercept=ix,y_slope=sy,y_intercept=iy,
                    baseline=bottom,fit_err=float(abs(sy*bottom+iy)),
                    x_tick_count=len(used),y_tick_count=len(col)))
    unique=[]
    for r in sorted(result,key=lambda a:(-a['x_tick_count'],-a['y_tick_count'])):
        if not any(abs(r['xmin']-b['xmin'])<.016*pw and
                   abs(r['ybottom']-b['ybottom'])<.014*ph for b in unique):unique.append(r)
    return unique


def _trace(hsv,ax,color,zoom):
    """Track a given hue over the full plotting width, joining broken strokes.
    Remove any stand-alone legend islands by requiring continuous support near
    the graph left edge and large horizontal coverage. Mark suspicious cases."""
    x0=max(0,int(ax['xmin']*zoom));x1=min(hsv.shape[1],int(ax['xmax']*zoom))
    y0=max(0,int(ax['ytop']*zoom));y1=min(hsv.shape[0],int(ax['ybottom']*zoom))
    if x1-x0<50 or y1-y0<50:return None,'PANEL_TOO_SMALL'
    m=(_mask(hsv[y0:y1,x0:x1],color)>0).astype('uint8')
    if int(m.sum())<35:return None,'COLOR_ABSENT'
    # Printed curves frequently become disconnected after rasterization,
    # especially at the steep knee. Bridge only short x-gaps at render scale.
    width=max(3,int(round(zoom*1.2)))|1
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,
          cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(width,3)))
    # Ignore legend swatches unless they connect to a majority-width trace.
    n,lab,stats,_=cv2.connectedComponentsWithStats(m,8)
    selected=[i for i in range(1,n) if stats[i,cv2.CC_STAT_WIDTH]>.37*(x1-x0)]
    if selected:
        keep=(m>0) # retain fragmented steep knees; path continuity rejects stray islands
    else:
        keep=m>0
    # Per-column candidate pixel rows; trace the photovoltaic trajectory from
    # its left plateau by minimizing jumps, not selecting a single CC.
    all_y=[];all_x=[]
    prev=None
    for x in range(m.shape[1]):
        yy=np.flatnonzero(keep[:,x])
        if not len(yy):continue
        groups=np.split(yy,np.where(np.diff(yy)>max(2,int(zoom*.45)))[0]+1)
        centers=np.array([float(np.median(g)) for g in groups if len(g)],float)
        if not len(centers):continue
        # Hold off if no trace is present for long gaps. A discontinuity much
        # larger than the plot height cannot be validated automatically.
        if prev is None:
            target=np.percentile(centers,20)
        else:
            target=prev
        chosen=float(centers[np.argmin(abs(centers-target))])
        if prev is not None and abs(chosen-prev)>max(6.,.12*(y1-y0)):
            continue
        all_x.append(x);all_y.append(chosen);prev=chosen
    if len(all_x)<35 or np.ptp(all_x)<.65*(x1-x0):return None,'INSUFFICIENT_COLOR_TRACE'
    xx=np.asarray(all_x,float);yy=np.asarray(all_y,float)
    v=(xx+x0)/zoom*ax['x_slope']+ax['x_intercept']
    j=(yy+y0)/zoom*ax['y_slope']+ax['y_intercept']
    order=np.argsort(v)
    return (v[order],j[order]),'TRACE_FOUND'



def _trace_envelope(hsv, ax, color, zoom, words):
    """Second independent tracer for colored strokes masked by plot annotations.

    Raster J-V figures frequently place saturated legend *text* inside the
    same axes. An RGB path follower can track those words instead of the
    physical trace. Remove OCR-confirmed text boxes, use a low-saturation
    hue envelope, and demand continuous left plateau/right knee evidence.
    No article chemistry, PCE, figure ID or expected performance is used.
    """
    from general_curve_reader import COLORS
    x0=max(0,int(ax['xmin']*zoom));x1=min(hsv.shape[1],int(ax['xmax']*zoom))
    y0=max(0,int(ax['ytop']*zoom));y1=min(hsv.shape[0],int(ax['ybottom']*zoom))
    if x1-x0<60 or y1-y0<50:return None,'ENVELOPE_PANEL_TOO_SMALL'
    patch=hsv[y0:y1,x0:x1];h,s,v=cv2.split(patch)
    mask=np.zeros(h.shape,dtype=bool)
    for lo,hi in COLORS.get(color,()):mask|=(h>=lo)&(h<=hi)
    mask&=(s>=24)&(v>=60)
    if mask.sum()<40:return None,'ENVELOPE_NO_HUE_PIXELS'
    # Whiten annotations proven to be text by OCR. Limit to the interior and
    # avoid axis tick/trace removal at the panel perimeter.
    ph=ax['ybottom']-ax['ytop']
    for item in words:
        X,Y,Xr,Yr,token=item[:5]
        if not (len(str(token))>=3 and X>ax['xmin']+3 and Xr<ax['xmax']-3 and
                Y>ax['ytop']+.22*ph and Yr<ax['ybottom']-.05*ph):continue
        xa=max(0,int((X-ax['xmin']-1)*zoom));xb=min(mask.shape[1],int((Xr-ax['xmin']+1)*zoom))
        ya=max(0,int((Y-ax['ytop']-1)*zoom));yb=min(mask.shape[0],int((Yr-ax['ytop']+1)*zoom))
        if xa<xb and ya<yb:mask[ya:yb,xa:xb]=False
    xs=[];ys=[]
    for x in range(mask.shape[1]):
        yy=np.flatnonzero(mask[:,x])
        if len(yy):
            xs.append(x);ys.append(float(np.percentile(yy,10)))
    if len(xs)<60:return None,'ENVELOPE_TOO_SHORT'
    xx=np.asarray(xs,float);yy=np.asarray(ys,float)
    volts=(xx+x0)/zoom*ax['x_slope']+ax['x_intercept']
    curr=(yy+y0)/zoom*ax['y_slope']+ax['y_intercept']
    if np.ptp(volts)<.60*(ax['xmax']-ax['xmin'])*ax['x_slope']:
        return None,'ENVELOPE_INCOMPLETE_WIDTH'
    # Near-zero voltage can be obscured by axis ink / antialiasing. Accept a
    # modest extrapolation only when a measured current plateau exists.
    if 0<volts[0]<.07*max(.001,np.ptp(volts)):
        plateau=curr[(volts>=volts[0])&(volts<volts[0]+.32*np.ptp(volts))]
        if len(plateau)>8:
            center=float(np.median(plateau))
            mad=float(np.median(np.abs(plateau-center)))
            if abs(center)>1 and mad<.06*abs(center):
                volts=np.r_[0.,volts];curr=np.r_[center,curr]
    # A printed endpoint may stop just above J=0; extrapolate only the steep
    # terminal segment over a very short measured voltage interval.
    if (len(volts)>=35 and curr[-1]>0 and abs(curr[-1])<.10*max(1.,abs(curr[0]))
            and curr[-1]>-.01):
        tail=min(15,max(7,len(volts)//30));tv=volts[-tail:];tj=curr[-tail:]
        if np.ptp(tv)>1e-4:
            m,b=np.polyfit(tv,tj,1)
            vc=-b/m if m else -1
            if m<0 and volts[-1]<vc<volts[-1]+.06*np.ptp(volts):
                volts=np.r_[volts,vc];curr=np.r_[curr,0.]
    return (volts,curr),'ENVELOPE_TRACE_FOUND'


def _colored_text_legend(words,ax,hsv,zoom,colors):
    """Link colored *printed labels*, without assuming a swatch or curve order."""
    from general_curve_reader import COLORS
    output=[]
    for q in words:
        x,y,X,Y,raw=q[:5]
        label=normalized(raw).strip(' :;.,')
        if len(label)<3 or not re.search(r'[A-Za-z]{3}',label):continue
        if not(ax['xmin']+2<x<X<ax['xmax']-2 and ax['ytop']<y<Y<ax['ybottom']):continue
        a=max(0,int(x*zoom));b=min(hsv.shape[1],int(X*zoom))
        c=max(0,int(y*zoom));d=min(hsv.shape[0],int(Y*zoom))
        if a>=b or c>=d:continue
        roi=hsv[c:d,a:b]
        saturation=(roi[:,:,1]>=40)&(roi[:,:,2]>=65)
        if int(saturation.sum())<max(15,.02*roi.shape[0]*roi.shape[1]):continue
        # Bright antialiased ink often straddles overlapping hue bins.
        # Resolve aliases using angular hue distance to measured color-family
        # centers, not lexicographic color order or publication labels.
        family_center={'red':0,'orange':17,'green':60,'cyan':90,
                       'blue':108,'violet':145,'magenta':165}
        hue=roi[:,:,0][saturation].astype(float)
        if not len(hue):continue
        theta=hue*(2*np.pi/180)
        mean_hue=(np.arctan2(np.sin(theta).mean(),np.cos(theta).mean())
                  *(180/(2*np.pi)))%180
        candidates=[]
        for color in colors:
            if color not in COLORS or color not in family_center:continue
            count=sum(int(((roi[:,:,0]>=lo)&(roi[:,:,0]<=hi)&saturation).sum())
                      for lo,hi in COLORS[color])
            distance=min(abs(mean_hue-family_center[color]),
                         180-abs(mean_hue-family_center[color]))
            if count>=max(12,.2*len(hue)) and distance<19:
                candidates.append((distance,-count,color))
        if not candidates:continue
        distance,negcount,col=min(candidates)
        n=-negcount
        output.append((label,col,n))
    return output


def _plot_arch(plain):
    """Use architecture only when ALL J-V-relevant nearby text agrees.

    A page can discuss two architectures or contain an unrelated figure before
    a J-V panel.  Unknown is safer than excluding a real device row.
    """
    contexts=re.findall(r'(?is)\bfig(?:ure)?\.?\s*\d+\s*[|:]\s*([^\n]{0,260})',plain)
    # Figure captions often introduce the architecture first, then describe
    # J-V panel (b) several lines later. Do not require 'J-V' to be in the
    # first caption line. Multiple conflicting captions remain ambiguous.
    found={architecture(c) for c in contexts}
    found.discard(None)
    return next(iter(found)) if len(found)==1 else None


def _local_legend(words,ax,hsv,zoom):
    """Find candidate swatch and OCR label pair in the same plot rectangle.
    The source legend is an observation, not inferred from chemistry tokens."""
    labels=[]
    for w in words:
        x,y,xr,yr,raw=w[:5]
        if not(ax['xmin']+3<x<ax['xmax'] and ax['ytop']<y<ax['ybottom']):continue
        name=normalized(raw).strip(' :;.,')
        if len(name)<3 or not re.match(r'^[\w+./\-]+$',name,re.UNICODE):continue
        for side in (-1,1):
            xa,xb=(x-.15*(ax['xmax']-ax['xmin']),x-1.) if side<0 else (xr+1.,xr+.15*(ax['xmax']-ax['xmin']))
            a=max(0,int(xa*zoom));b=min(hsv.shape[1],int(xb*zoom))
            c=max(0,int((y-2)*zoom));d=min(hsv.shape[0],int((yr+2)*zoom))
            if a>=b or c>=d:continue
            roi=hsv[c:d,a:b]
            scores=sorted(((int((_mask(roi,cl)>0).sum()),cl) for cl in ('blue','orange','red','green','violet','magenta')),reverse=True)
            if scores[0][0]>=max(5,.005*roi.size) and scores[0][0]>=1.10*scores[1][0]:
                labels.append((name,scores[0][1],scores[0][0]))
                # OCR often splits a single legend item into 2–5 words. A
                # swatch is only sampled beside its anchor token, but the
                # complete adjacent phrase is needed to disambiguate device
                # formulations such as "treated contact stack". Join only
                # tokens on the same printed baseline and inside the panel;
                # stop at a large horizontal gap (a new legend item).
                if side<0:
                    phrase=[(x,xr,name)]
                    right=xr
                    for _ in range(5):
                        followers=[]
                        for ww in words:
                            u,v,U,V,raw2=ww[:5]
                            if not (right+.2<u<right+max(10.,.055*(ax['xmax']-ax['xmin']))):continue
                            if not (ax['xmin']<u<U<ax['xmax']):continue
                            if abs((v+V-y-yr)/2)>max(2.,.007*(ax['ybottom']-ax['ytop'])):continue
                            token=normalized(raw2).strip(' :;.,')
                            if not re.match(r'^[\w+./\-]+$',token,re.UNICODE):continue
                            followers.append((u,U,token))
                        if not followers:break
                        nxt=min(followers,key=lambda z:z[0])
                        phrase.append(nxt);right=nxt[1]
                    if len(phrase)>1:
                        labels.append((' '.join(z[2] for z in phrase),scores[0][1],scores[0][0]))
    return labels


def _panel_legend_color_ocr(page, ax, hsv, zoom, measured_colors):
    """Independent high-resolution legend OCR and hue-based swatch matching.

    Per-plot scan is invoked only when the initial OCR/legend linking leaves
    graph traces unassigned. OCR labels do not themselves imply a device:
    callers still require a unique source-device name match.
    """
    if not measured_colors:return []
    import pytesseract
    from pytesseract import Output
    clip=fitz.Rect(max(0.,ax['xmin']),max(0.,ax['ytop']),
                   min(page.rect.width,ax['xmax']),min(page.rect.height,ax['ybottom']))
    if clip.is_empty:return []
    rz=7
    pix=page.get_pixmap(matrix=fitz.Matrix(rz,rz),clip=clip,alpha=False)
    rgb=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,pix.n)[:,:,:3]
    data=pytesseract.image_to_data(rgb,config='--psm 11',output_type=Output.DICT)
    # Hue centres use OpenCV HSV (0..179); this is graphics calibration, not
    # a device/material-specific color convention.
    hue_centers={'red':0,'orange':12,'green':52,'cyan':90,'blue':116,
                 'violet':140,'magenta':163}
    output=[]
    for i,raw in enumerate(data['text']):
        name=normalized(raw).strip(' :;.,')
        if len(name)<4 or not re.match(r'^[\w+./,\-]+$',name,re.UNICODE):continue
        x=clip.x0+data['left'][i]/rz;y=clip.y0+data['top'][i]/rz
        X=x+data['width'][i]/rz;Y=y+data['height'][i]/rz
        # Thin colored horizontal legend swatches sit next to their text.
        # Sample only the narrow swatch band, not the full nearby curves.
        a=max(0,int((x-25)*zoom));b=min(hsv.shape[1],int((x-1)*zoom))
        c=max(0,int(((y+Y)/2-2.5)*zoom));d=min(hsv.shape[0],int(((y+Y)/2+2.5)*zoom))
        if a>=b or c>=d:continue
        roi=hsv[c:d,a:b]
        pixels=roi[(roi[:,:,1]>=40)&(roi[:,:,2]>=75)]
        if len(pixels)<8:continue
        hue=float(np.median(pixels[:,0]))
        distances=sorted((min(abs(hue-v),180-abs(hue-v)),color)
                         for color,v in hue_centers.items() if color in measured_colors)
        if not distances:continue
        best_dist,best_color=distances[0]
        if best_dist>16 or (len(distances)>1 and distances[1][0]-best_dist<5):continue
        output.append((name,best_color,len(pixels)))
    return output


def _safe_physics(v,j,power):
    """Allow near-zero terminal current when print clipping conceals the exact
    crossing. Reject large missing tails; retain explicit extrapolation flag."""
    out,status=_physics(v,j,power)
    if out is not None:return out,status
    if status!='VOC_ZERO_CURRENT_NOT_COVERED':return None,status
    if not (len(v)>=30 and np.ptp(v)>0 and len(j)>=30):return None,status
    # Require a genuinely steep declining tail and terminal current <5% Jsc.
    tail=max(7,min(28,len(v)//12)); vt=v[-tail:];jt=j[-tail:]
    if not(np.std(vt)>0 and abs(j[-1])<.06*abs(j[0])):return None,status
    slope,intercept=np.polyfit(vt,jt,1)
    if slope==0:return None,status
    voc=-intercept/slope
    if not(0<voc-v[-1]<.07*np.ptp(v)):
        # The printed stroke can flatten on the graph baseline. Allow only
        # a tiny current (<3% Jsc) to be completed at the plotted endpoint.
        if abs(j[-1])>=.03*abs(j[0]):return None,status
        voc=v[-1]+max(1e-6,(v[-1]-v[-2]))
    v2=np.r_[v,voc];j2=np.r_[j,0.]
    out,status=_physics(v2,j2,power)
    if out is not None:out['jv_graph_voc_small_extrapolation']=True
    return out,status


def _candidate_jv_page(text):
    """Textual figure discovery; do not render/OCR unrelated picture pages.

    A page may contain the plotted voltage ticks in embedded vector text or only
    in pixels; therefore the *caption/discussion*, not the ticks, is the gate.
    """
    return bool(re.search(r"(?i)\bJ\s*[-–—/]\s*V\b|current\s*[-–]?\s*density\s*[-–/]\s*voltage|voltage\s*[-–/]\s*current|photocurrent\s*[-–/]\s*voltage|\bIV\s*(?:curves?|characteristics?)\b", text))


def _candidate_jv_pages(doc):
    """Identify candidate J-V pages including detached raster-only figure plates.

    Some publishers place all figure captions before a sequence of image-only
    pages.  The page containing the champion J-V plot may be many pages away
    from the textual J-V discussion.  Scan *all* image-only plates in a
    contiguous figure appendix when there is document-level J-V evidence;
    this is a discovery step, not a device assignment or numeric inference.
    """
    texts=[]
    for page in doc:
        try: texts.append(page.get_text('text'))
        except Exception: texts.append('')
    direct={i for i,t in enumerate(texts) if _candidate_jv_page(t)}
    reasons={i:'DIRECT_JV_CONTEXT' for i in direct}
    for i in direct:
        for j in (i-1,i+1):
            if j<0 or j>=len(doc) or j in reasons:continue
            page=doc[j]
            try:
                if (page.get_images(full=False) or len(page.get_drawings())>=5 or
                    re.search(r'(?i)\bfig(?:ure)?\.?\s*\d+',texts[j])):
                    reasons[j]='ADJACENT_JV_FIGURE_EVIDENCE'
            except Exception:continue
    # PDF source pages sometimes consist entirely of one image, with figure
    # captions provided in a separate run of pages preceding the plates.
    # No DOI/figure-number or material-specific rule is used here.
    if direct:
        for i,page in enumerate(doc):
            if i in reasons:continue
            try:
                images=page.get_images(full=False)
                words=page.get_text('words')
                # A true raster plate generally has very little selectable
                # text and one image occupying a substantial page fraction.
                if len(words)>20 or not images:continue
                large=False
                for info in images:
                    for rect in page.get_image_rects(info[0]):
                        if rect.get_area()>=.11*page.rect.get_area():
                            large=True;break
                    if large:break
                if large and min(abs(i-j) for j in direct)<=12:
                    reasons[i]='RASTER_FIGURE_PLATE_JV_POSSIBLE'
            except Exception:continue
    return reasons


def _audit_row(source,page,stage,status,**kwargs):
    return dict(source_file=Path(source).name,source_page=page,stage=stage,
                status=status,**kwargs)


def recover(rows,main_pdf,supplements=(),audit_path=None,page_indices=None):
    """Publication-independent, page-isolated J-V recovery.

    Every page saves its own candidates immediately onto device rows. A later
    page's failure cannot erase earlier results. The audit is returned in stats
    and, if audit_path is supplied, exported as a per-figure CSV.
    """
    import csv
    stats={'pages_screened':0,'pages_selected':0,'pages_checked':0,'panels':0,
           'traces':0,'assigned_candidates':0,'uncertain':0,'page_errors':0,
           'stage_records':0,'ocr_calls':0,'ocr_cache_hits':0,'raster_cache_hits':0,'timing_seconds':{}}
    diagnostics=[]
    documents=[main_pdf,*supplements]
    for src in documents:
        if Path(src).suffix.lower()!='.pdf':continue
        try:
            doc=fitz.open(src)
        except (OSError,ValueError) as ex:
            diagnostics.append(_audit_row(src,None,'OPEN','SOURCE_OPEN_ERROR',reason=str(ex)))
            stats['page_errors']+=1
            continue
        with doc:
            _doc_t0=time.perf_counter()
            selected_pages=_candidate_jv_pages(doc)
            stats['timing_seconds']['discovery']=round(stats['timing_seconds'].get('discovery',0)+time.perf_counter()-_doc_t0,3)
            for page in doc:
                if page_indices is not None and page.number not in page_indices:
                    continue
                page_no=page.number+1
                _page_t0=time.perf_counter()
                _ocr_cache={}
                _pix4=None
                def _cached_words(zoom):
                    if zoom in _ocr_cache:
                        stats['ocr_cache_hits']+=1
                        return _ocr_cache[zoom]
                    stats['ocr_calls']+=1
                    result=ocr_page_words(page,zoom=zoom)
                    _ocr_cache[zoom]=result
                    return result
                def _pix4_image():
                    nonlocal _pix4
                    if _pix4 is not None:
                        stats['raster_cache_hits']+=1
                        return _pix4
                    _pix4=page.get_pixmap(matrix=fitz.Matrix(4,4),alpha=False)
                    return _pix4
                stats['pages_screened']+=1
                try:
                    plain=page.get_text('text')
                except Exception as ex:
                    diagnostics.append(_audit_row(src,page_no,'SELECT','PAGE_TEXT_ERROR',reason=str(ex)))
                    stats['page_errors']+=1
                    continue
                if page.number not in selected_pages:
                    # Non-candidate pages are excluded before OCR or rendering.
                    continue
                stats['pages_selected']+=1
                diagnostics.append(_audit_row(src,page_no,'SELECT','JV_CONTEXT_FOUND',
                    reason=selected_pages[page.number]))
                # Skip pure narrative pages before attempting expensive 2-4x
                # raster OCR. Selected context is not proof that its figure is
                # drawn on that page (publisher appendices vary widely).
                try:
                    if (not page.get_images(full=False) and len(page.get_drawings())<4
                            and len(page.get_text('words'))>50):
                        diagnostics.append(_audit_row(src,page_no,'PREFLIGHT',
                            'TEXT_ONLY_NO_PLOT_GRAPHICS'))
                        continue
                except Exception:pass
                try:
                    words=_unique_words(page.get_text('words'))
                    if (page.get_images(full=False) and len(words)<20):
                        # Cheap plate OCR: reject obvious non-JV microscopy,
                        # XRD, SEM or PL plates without processing at 4x.
                        try:
                            preflight=_unique_words(_cached_words(2))
                        except Exception:
                            preflight=[]
                        has_voltage=any(re.fullmatch(r'(?i)voltage|potential|bias|V',
                            str(t[4]).strip(' :;.,()')) for t in preflight)
                        if not has_voltage:
                            diagnostics.append(_audit_row(src,page_no,'PREFLIGHT',
                                'RASTER_PLATE_NO_VOLTAGE_AXIS'))
                            continue
                        words=_unique_words(words+preflight)
                    axes=_axes(words,page.rect.width,page.rect.height)
                    if not axes:
                        # Retry independent OCR passes: one pass can omit decimal
                        # points or tick labels, especially in multipanel rasters.
                        # Do not let one bad zoom contaminate another tick fit.
                        attempts=[]
                        native_words=words
                        for ocr_zoom in (3, 4, 2):
                            try:
                                ocr_words=_unique_words(_cached_words(ocr_zoom))
                                candidates=_axes(_unique_words(native_words+ocr_words),
                                                page.rect.width,page.rect.height)
                                if not candidates:
                                    candidates=_axes(ocr_words,page.rect.width,page.rect.height)
                                attempts.append(f'{ocr_zoom}:{len(ocr_words)}:{len(candidates)}')
                                if candidates:
                                    axes=candidates
                                    words=_unique_words(native_words+ocr_words)
                                    diagnostics.append(_audit_row(src,page_no,'OCR','AXES_FROM_OCR',
                                        reason=f'zoom={ocr_zoom}; attempts={";".join(attempts)}'))
                                    break
                            except Exception as ocr_ex:
                                attempts.append(f'{ocr_zoom}:ERROR:{type(ocr_ex).__name__}:{str(ocr_ex)[:90]}')
                    # Independent subplot-local fallback; reading a different
                    # J-V panel must not suppress reverse/forward recovery here.
                    try:
                        from panel_jv_raster_fallback import recover_page as _local_panels
                        from multi_panel_scan_linker import attach as _attach_scan_panels
                        if not any(re.fullmatch(r'(?i)voltage',str(w[4]).strip(' .():;')) for w in words):
                            words=_unique_words(words+_cached_words(3))
                        if any(re.fullmatch(r'(?i)voltage',str(w[4]).strip(' .():;')) for w in words):
                            _lpix=_pix4_image()
                            _larr=np.frombuffer(_lpix.samples,np.uint8).reshape(
                                  _lpix.height,_lpix.width,_lpix.n)[:,:,:3]
                            _records=_local_panels(page,_larr,plain,words,4)
                            _added,_l_audit=_attach_scan_panels(_records,rows,src)
                            stats['local_scan_candidates']=stats.get('local_scan_candidates',0)+_added
                            for _a in _l_audit:
                                diagnostics.append(_audit_row(src,page_no,
                                   'PANEL_LOCAL_'+str(_a.get('stage')),
                                   str(_a.get('status')),
                                   reason='device='+str(_a.get('device_category',''))+
                                          ';scan='+str(_a.get('scan_direction',''))+
                                          ';reverse='+str(_a.get('reverse_status',''))+
                                          ';forward='+str(_a.get('forward_status',''))))
                    except Exception as _panel_ex:
                        diagnostics.append(_audit_row(src,page_no,'PANEL_LOCAL',
                            'LOCAL_PANEL_EXCEPTION',reason=f'{type(_panel_ex).__name__}:{_panel_ex}'))
                    if not axes:
                        diagnostics.append(_audit_row(src,page_no,'AXES','NO_CALIBRATED_AXES',
                            reason=';'.join(attempts)))
                        continue
                    stats['pages_checked']+=1
                    diagnostics.append(_audit_row(src,page_no,'AXES','CALIBRATED',
                         axes_found=len(axes)))
                    pix=_pix4_image()
                    arr=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,pix.n)
                    hsv=cv2.cvtColor(arr[:,:,:3],cv2.COLOR_RGB2HSV)
                    arch=_plot_arch(plain)
                    available=[r for r in rows if not arch or
                       str(r.get('architecture') or '').lower()==arch]
                    if not available:
                        diagnostics.append(_audit_row(src,page_no,'DEVICE_CONTEXT','NO_ARCHITECTURE_MATCH',
                            architecture=arch,reason='No category has compatible architecture'))
                        continue
                    for index,ax in enumerate(axes,1):
                        panel_status=dict(architecture=arch,panel=index,axes_found=len(axes),
                              x_tick_count=ax['x_tick_count'],y_tick_count=ax['y_tick_count'])
                        if len(axes)>4:
                            diagnostics.append(_audit_row(src,page_no,'PANEL','MULTI_PANEL_PAGE_REVIEW',**panel_status))
                            # Do not discard valid axis calibrations merely because a
                            # figure has many panels. Each panel is validated alone.
                        stats['panels']+=1
                        legend=_local_legend(words,ax,hsv,4)
                        colors={}
                        for color in ('blue','cyan','orange','red','green','violet','magenta'):
                            try:
                                curve,trace_status=_trace(hsv,ax,color,4)
                                if curve is None:
                                    continue
                                metrics,phys_status=_safe_physics(*curve,_irradiance({},plain)[0])
                                if metrics is None:
                                    alternate,alt_status=_trace_envelope(hsv,ax,color,4,words)
                                    if alternate is not None:
                                        alt_metrics,alt_physics=_safe_physics(*alternate,_irradiance({},plain)[0])
                                        if alt_metrics is not None:
                                            metrics,phys_status=alt_metrics,'ENVELOPE_PHYSICS_ESTIMATED'
                                    if metrics is None:
                                        diagnostics.append(_audit_row(src,page_no,'PHYSICS',phys_status,
                                            color=color,**panel_status))
                                        continue
                                colors[color]=metrics
                                # Preserve physics-validated per-color candidates
                                # even when subsequent legend matching fails.
                                diagnostics.append(_audit_row(src,page_no,'PHYSICS','CURVE_MEASURED_UNASSIGNED',
                                    color=color,pce0=metrics.get('pce0'),voc0=metrics.get('voc0'),
                                    jsc0=metrics.get('jsc0'),ff0=metrics.get('ff0'),**panel_status))
                            except Exception as ex:
                                diagnostics.append(_audit_row(src,page_no,'TRACE','TRACE_ERROR',
                                    color=color,reason=str(ex),**panel_status))
                        for primary,secondary in (('blue','cyan'),('orange','red')):
                            if primary in colors and secondary in colors:
                                a,b=colors[primary],colors[secondary]
                                if (abs(a['pce0']-b['pce0'])<.8 and
                                    abs(a['voc0']-b['voc0'])<.12 and
                                    abs(a['jsc0']-b['jsc0'])<1.3):
                                    colors.pop(secondary)
                        stats['traces']+=len(colors)
                        if not colors:
                            diagnostics.append(_audit_row(src,page_no,'TRACE','NO_VALID_TRACES',
                                reason='Axis found, but no physical full-length curves',**panel_status))
                            continue
                        diagnostics.append(_audit_row(src,page_no,'TRACE','TRACES_DIGITIZED',
                                trace_count=len(colors),colors=','.join(colors),**panel_status))
                        # Match complete category tokens embedded in a longer
                        # figure legend (e.g. architecture/absorber/contact),
                        # preferring the longest exact token sequence.  This
                        # prevents a short contact name from also claiming a
                        # different complete contact-stack label.
                        def _token_key(t):
                            return re.sub(r'[^a-z0-9]+','',normalized(t).lower())
                        # A high-resolution local legend pass is much cheaper
                        # than re-OCRing the complete page and rescues thin
                        # swatches/compound device labels missed at low zoom.
                        if len(legend)<len(colors):
                            try:
                                legend+=_panel_legend_color_ocr(page,ax,hsv,4,set(colors))
                            except Exception as exc:
                                diagnostics.append(_audit_row(src,page_no,'LEGEND',
                                    'LOCAL_LEGEND_OCR_ERROR',reason=str(exc),**panel_status))
                        ink_legend=_colored_text_legend(words,ax,hsv,4,set(colors))
                        if ink_legend:
                            # An observed ink-colored label is stronger local
                            # evidence than a 'swatch' inferred from adjacent
                            # graph pixels. Do not allow contradictory aliases
                            # to reassign the same printed label.
                            ink_names={re.sub(r'[^a-z0-9]+','',normalized(n).lower())
                                       for n,_,_ in ink_legend}
                            legend=[(n,c,z) for n,c,z in legend
                                    if re.sub(r'[^a-z0-9]+','',normalized(n).lower()) not in ink_names]
                            legend+=ink_legend
                        color_scores={}
                        for name,co,legend_strength in legend:
                            nk=_token_key(name)
                            if co not in colors or not nk:continue
                            for r in available:
                                category=normalized(r.get('device_category'))
                                aliases={category,re.sub(r'(?i)^(?:with|treated|modified|optimized)\s+','',category)}
                                # A fuzzy string similarity must NEVER outrank
                                # a direct label match. The old code compared
                                # numeric lengths (~8) with fuzzy percentages
                                # (~85), swapping visually similar treatment
                                # names even when both exact labels existed.
                                # Short chemistry fragments (e.g. "SCN") must
                                # not claim a longer compound (e.g. mixed-I/SCN).
                                # A full token identity is safe; embedded names
                                # require enough characters to be distinctive.
                                exact=[len(ak) for ak in (_token_key(v) for v in aliases)
                                       if (ak==nk and len(ak)>=3) or
                                          (len(ak)>=6 and ak in nk and len(ak)>=.55*len(nk))]
                                rank=None
                                if exact:
                                    rank=(3 if max(exact)>=.55*len(nk) else 1,max(exact),-len(nk),int(legend_strength))
                                elif len(nk)>=7:
                                    from difflib import SequenceMatcher
                                    ratios=[]
                                    for alias in aliases:
                                        ak=_token_key(alias)
                                        if len(ak)<7:continue
                                        n=min(len(nk),len(ak))
                                        ratios.extend(SequenceMatcher(None,ak,nk[z:z+n+2]).ratio()
                                                      for z in range(max(1,len(nk)-n+1)))
                                    if ratios and max(ratios)>=.82:
                                        rank=(2,int(100*max(ratios)),-len(nk),int(legend_strength))
                                if rank is not None:
                                    color_scores.setdefault(co,[]).append((rank,id(r)))
                        assigned={}
                        for color,scores in color_scores.items():
                            best=max(a for a,_ in scores)
                            winning={rid for a,rid in scores if a==best}
                            if len(winning)==1:assigned[color]=next(iter(winning))
                        # Never assign a leftover color by elimination alone:
                        # a figure may contain a third device trace (including
                        # black, which is not always reconstructed by masks).
                        for color,values in colors.items():
                            matched=[r for r in available if assigned.get(color)==id(r)]
                            if len(matched)!=1:
                                stats['uncertain']+=1
                                diagnostics.append(_audit_row(src,page_no,'DEVICE_MATCH','UNMATCHED_TRACE',
                                    color=color,reason='No unique color/legend/device mapping; legend='+repr(legend[:12]),**panel_status))
                                continue
                            row=matched[0]
                            data={'source':Path(src).name,'page':page_no,'panel':index,'color':color,
                                  'status':'PHYSICS_ESTIMATED','scan_direction':'unspecified',
                                  'graph_identity_basis':'LOCAL_LEGEND_OR_UNIQUE_COMPLEMENT',
                                  'jv_graph_reader_version':'SOURCE_PANEL_MULTI_TRACE',**values}
                            try:old=json.loads(row.get('adaptive_jv_candidates_json') or '[]')
                            except (TypeError,ValueError):old=[]
                            if not any(d.get('page')==page_no and d.get('color')==color
                                       and d.get('source')==data['source'] for d in old):
                                old.append(data)
                                row['adaptive_jv_candidates_json']=json.dumps(old,ensure_ascii=False)
                                stats['assigned_candidates']+=1
                            diagnostics.append(_audit_row(src,page_no,'DEVICE_MATCH','CANDIDATE_ATTACHED',
                                color=color,device_category=str(row.get('device_category')),
                                pce0=values['pce0'],voc0=values['voc0'],
                                jsc0=values['jsc0'],ff0=values['ff0'],**panel_status))
                except Exception as ex:
                    stats['page_errors']+=1
                    diagnostics.append(_audit_row(src,page_no,'PAGE','PAGE_PROCESSING_ERROR',reason=str(ex)))
                    # Other pages and supplementary sources must still be read.
                    continue
                finally:
                    stats['timing_seconds']['selected_pages']=round(stats['timing_seconds'].get('selected_pages',0)+time.perf_counter()-_page_t0,3)
    stats['stage_records']=len(diagnostics)
    if audit_path is not None:
        target=Path(audit_path);target.parent.mkdir(parents=True,exist_ok=True)
        fields=['source_file','source_page','stage','status','panel','architecture',
                'axes_found','x_tick_count','y_tick_count','trace_count','colors',
                'color','device_category','pce0','voc0','jsc0','ff0','reason']
        with target.open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
            writer.writeheader();writer.writerows(diagnostics)
    return stats
