"""Find a color component in a visually selected search region, then review every box."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from acquire import HERE,STAGE,read,save

# Scene, episode, raw frame sample index, rough region, hue class. The final
# labels are reviewed on paired frames at full resolution before freezing.
def selections():
    rows=[]
    def add(scene,episodes,kind,rough,color,step=0):
        for ep in episodes:rows.append((scene,ep,step,kind,rough,color))
    add(7,[0,3,7,10,14,18,23],"whole",(.16,.68,.49,.99),"yellow")
    add(8,[0,4,10,16,22,30],"whole",(.18,.42,.77,.98),"green")
    add(11,[0,4,13,25,37,46],"region_only",(.02,.56,.88,.98),"blue")
    add(28,[0,3,7,12,17],"region_only",(.38,.12,.95,.92),"red")
    add(22,[0],"whole",(.08,.59,.24,.77),"mint",3)
    add(22,[4],"whole",(.20,.55,.40,.83),"orange",3)
    add(22,[11],"whole",(.12,.57,.27,.86),"blue",3)
    add(22,[19],"whole",(.14,.50,.38,.80),"blue",3)
    add(22,[27],"whole",(.15,.50,.45,.83),"orange",3)
    add(22,[35],"region_only",(.15,.50,.44,.83),"orange",3)
    add(22,[44],"region_only",(.16,.49,.41,.85),"blue",3)
    add(22,[55],"whole",(.16,.48,.46,.85),"pink",3)
    return rows

HUES={"yellow":(7,40,95),"green":(55,104,80),"blue":(92,131,80),"red":(165,12,125),
      "orange":(170,18,115),"mint":(65,100,34),"pink":(0,20,27)}

def candidate(image,region,color):
    rgb=np.asarray(image);h,w=rgb.shape[:2]
    h0,h1,sat=HUES[color];hue,s,v=cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    selected=((hue>=h0)&(hue<=h1)) if h0<=h1 else ((hue>=h0)|(hue<=h1))
    pix=np.zeros_like(hue)
    x,y,x1,y1=np.rint(np.array(region)*[w,h,w,h]).astype(int)
    if color=="pink":selected &= (v>142)&(s<100)
    pix[y:y1,x:x1]=(selected & (s>=sat)&(v>42))[y:y1,x:x1].astype(np.uint8)
    pix=cv2.morphologyEx(pix,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,lab,stats,_=cv2.connectedComponentsWithStats(pix)
    if n==1:raise ValueError("No candidate")
    X,Y,W,H,_=max(stats[1:],key=lambda row:row[-1])
    return [int(max(0,X-2)),int(max(0,Y-2)),int(min(w,X+W+2)),int(min(h,Y+H+2))]

def make_review(records):
    for start in range(0,len(records),8):
        batch=records[start:start+8]; sheet=Image.new("RGB",(680,170*len(batch)),"white")
        draw=ImageDraw.Draw(sheet)
        for j,record in enumerate(batch):
            code,step=record["code"],record["pos"]
            imgs=[Image.open(STAGE/f"{code}-{i}.png").convert("RGB") for i in (step,6)]
            x,y,x1,y1=record["pixel_box"];w,h=imgs[0].size
            draw.text((0,j*170),f"{code} {step}/6 {record['scope']}",fill="black")
            for k,img in enumerate(imgs):
                foreground=img.copy()
                ImageDraw.Draw(img).rectangle((x,y,x1,y1),outline="lime",width=2)
                img.thumbnail((190,140));sheet.paste(img,(k*190,j*170+21))
                around=18
                roi=foreground.crop((max(0,x-around),max(0,y-around),min(w,x1+around),min(h,y1+around)))
                roi.thumbnail((125,140));sheet.paste(roi,(385+k*134,j*170+22))
        sheet.save(STAGE/f"box-review-{start//8}.jpg",quality=92)

def main():
    records=[]
    for scene,ep,step,scope,region,color in selections():
        code=f"s{scene:03d}c0e{ep:03d}"
        im=Image.open(STAGE/f"{code}-{step}.png").convert("RGB")
        box=candidate(im,region,color)
        records.append(dict(code=code,scene=scene,pos=step,neg=6,scope=scope,pixel_box=box))
    last={0:(8,388,258,42,28),3:(10,448,166,32,22),8:(10,424,130,30,20),
        14:(10,390,110,28,17),20:(9,517,218,39,30),26:(10,422,148,32,27),
        32:(11,438,120,28,22),39:(10,244,312,34,48),45:(11,382,194,26,30),51:(11,455,194,35,20)}
    for ep,(step,x,y,w,h) in last.items():
        records.append(dict(code=f"s035c1e{ep:03d}",scene=35,pos=step,neg=6,scope="whole",
            pixel_box=[x-3,y-3,x+w+3,y+h+3]))
    for ep,rough,col in [(0,(.32,.43,.68,.83),"green"),(7,(.10,.31,.40,.76),"blue"),
                          (26,(.33,.46,.72,.90),"blue"),(58,(.58,.24,.90,.64),"green")]:
        code=f"s037c1e{ep:03d}"
        box=candidate(Image.open(STAGE/f"{code}-0.png").convert("RGB"),rough,col)
        records.append(dict(code=code,scene=37,pos=0,neg=6,scope="region_only",pixel_box=box))
    save(STAGE/"annotations.json",records);make_review(records)
if __name__=="__main__":main()
