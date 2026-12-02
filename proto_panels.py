import fitz, numpy as np, cv2, pytesseract, re
from source_jv_panel_recovery import _x_calibration
p=fitz.open('/mnt/data/1-s2.0-S2095927321001705-am(2).pdf')[11]
words=[]
for w in p.get_text('words'):
 words.append(w)
# cropped OCR each Voltage label: use full page zoom 3 OCR for label positions
from general_curve_reader import ocr_page_words
words+=ocr_page_words(p,zoom=3)
labels=[w for w in words if 'Voltage' in str(w[4])]
for w in labels:
 print('LABEL',w[:5]);cx=(w[0]+w[2])/2; cy=w[1]
 clip=fitz.Rect(max(0,cx-85),cy-115,min(595,cx+85),cy+15)
 pix=p.get_pixmap(matrix=fitz.Matrix(5,5),clip=clip,alpha=False)
 im=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,pix.n)
 d=pytesseract.image_to_data(im,config='--psm 11',output_type=pytesseract.Output.DICT)
 ticks=[];allwords=[]
 for i,t in enumerate(d['text']):
  if not t.strip():continue
  x=clip.x0+(d['left'][i]+d['width'][i]/2)/5
  y=clip.y0+(d['top'][i]+d['height'][i]/2)/5
  allwords.append((round(x),round(y),t))
  u=t.strip('()[]{}.,:; ').replace('−','-')
  try:v=float(u)
  except:continue
  if cy-22<y<cy-2 and abs(x-cx)<90:ticks.append((x,y,v,t))
 print('ticks',ticks)
 print('xcal',_x_calibration(ticks))
 print('y words',[(x,y,t) for x,y,t in allwords if y<cy-20 and x<cx-25])
