"""Find callouts to review in the official booklets. Do not redistribute the PDF artwork."""
import argparse
from pathlib import Path
import pymupdf
import numpy as np
from PIL import Image,ImageDraw,ImageOps

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/"assets/guides/truck31146/sources"


def art(doc,xref):
    pix=pymupdf.Pixmap(doc,xref)
    if pix.n>3:
        pix=pymupdf.Pixmap(pymupdf.csRGB,pix)
    a=np.frombuffer(pix.samples,np.uint8).reshape(pix.h,pix.w,pix.n)
    masks=doc.xref_get_key(xref,"SMask")
    img=Image.fromarray(a[...,:3] if pix.n>=3 else a[...,0]).convert("RGB")
    if masks[0]=="xref":
        alpha=pymupdf.Pixmap(doc,int(masks[1].split()[0]))
        mask=Image.frombytes("L",(alpha.w,alpha.h),alpha.samples).resize(img.size)
        white=Image.new("RGB",img.size,"white");white.paste(img,mask=mask);img=white
    return img


def normalized(img):
    px=np.asarray(img)
    y,x=np.nonzero(px.min(2)<215)
    if not len(y):
        return np.ones((64,64,3),np.float32)*255
    img=img.crop((x.min(),y.min(),x.max()+1,y.max()+1))
    stamp=Image.new("RGB",(64,64),"white")
    img=ImageOps.contain(img,stamp.size)
    stamp.paste(img,((64-img.width)//2,(64-img.height)//2))
    return np.asarray(stamp,dtype=np.float32)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("element",nargs="?",choices=["4243819","300121"],default="4243819")
    element=parser.parse_args().element
    OUT=ROOT/"tmp"/("truck-"+element+"-review")
    OUT.mkdir(parents=True,exist_ok=True)
    with pymupdf.open(SRC/"6497657.pdf") as inv:
        for page in inv:
            hits=page.search_for(element)
            if not hits:
                continue
            text=hits[0]
            rect=pymupdf.Rect(text.x0-3,text.y0-42,text.x1+16,text.y1+4)
            page.get_pixmap(matrix=pymupdf.Matrix(4,4),clip=rect).save(OUT/"inventory.png")
            names=page.get_image_info(xrefs=True)
            nearest=sorted((r for r in names if r["xref"] and 0<text.y0-r["bbox"][1]<65 and abs(text.x0-r["bbox"][0])<8),
                           key=lambda r:abs(text.y0-r["bbox"][3])+abs(text.x0-r["bbox"][0]))
            assert nearest
            ref=normalized(art(inv,nearest[0]["xref"]))
            print("Inventory",page.number+1,nearest[0]["xref"],text,nearest[0]["bbox"])
            break
        else:
            raise ValueError("Element not found")
    with pymupdf.open(SRC/"6497655.pdf") as doc:
        refs={}
        for page in list(doc)[3:65]:
            counts=[w for w in page.get_text("words") if w[4].endswith("x") and w[4][:-1].isdigit()]
            for obj in page.get_image_info(xrefs=True):
                x,y,X,Y=obj["bbox"]; key=obj["xref"]
                if key and any(abs(q[0]-x)<6 and abs(q[1]-Y)<5 for q in counts):
                    refs.setdefault(key,[]).append(page.number+1)
        ranked=[]
        for key,pages in refs.items():
            img=art(doc,key)
            score=float(abs(normalized(img)-ref).mean())
            ranked.append((score,key,pages,img))
        ranked.sort(key=lambda z:z[0])
        canvas=Image.new("RGB",(600,98),"white"); draw=ImageDraw.Draw(canvas)
        for i,(score,key,pages,img) in enumerate(ranked[:8]):
            tile=ImageOps.contain(img,(70,60))
            canvas.paste(tile,(i*75,0))
            draw.text((i*75,62),str(key),fill="black");draw.text((i*75,78),str(pages[0]),fill="black")
        canvas.save(OUT/"callouts.png")
        print("Closest",[(round(s,2),i,p) for s,i,p,_ in ranked[:6]])
        for page_id in set(ranked[0][2]):
            doc[page_id-1].get_pixmap(matrix=pymupdf.Matrix(1.6,1.6)).save(OUT/f"page-{page_id}.png")


if __name__=="__main__":
    main()
