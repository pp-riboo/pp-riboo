"""Build evaluation-only labels from registered (canonical, actually assembled) geometry."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageOps

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text('utf-8'))
def write(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf-8')

@lru_cache(maxsize=30)
def mesh(p):
    vertices=[]; faces=[]
    for line in p.read_text().splitlines():
        if line.startswith('v '):vertices.append(tuple(map(float,line.split()[1:4])))
        elif line.startswith('f '):
            ids=[int(v.split('/')[0])-1 for v in line.split()[1:]]
            for i in range(1,len(ids)-1):faces.append([ids[0],ids[i],ids[i+1]])
    v=np.array(vertices); faces=np.array(faces,dtype=int)
    xyz={tuple(e) for e in np.rint(v*10000).astype(np.int32)}
    return v,faces,xyz

def depth(geo,pose,camera,size,original):
    v,f,_=geo
    r=np.array(pose['rvec']); t=np.array(pose['tvec']); K=np.array(camera['intrinsics_mtx'])
    points,_=cv2.projectPoints(v,r,t,K,np.array(camera['dist_coeffs']))
    points=points[:,0,:]*np.array(size)/np.array(original)
    z=(v@cv2.Rodrigues(r)[0].T+t)[:,2]
    uv=points[f]; zz=z[f]; w,h=size
    low=np.maximum(np.floor(uv.min(1)).astype(int),[0,0]);hi=np.minimum(np.ceil(uv.max(1)).astype(int),[w-1,h-1]);wh=(hi-low+1).clip(min=0);lens=wh[:,0]*wh[:,1]
    canvas=np.full(w*h,np.inf,np.float32)
    for k in range(0,len(f),512):
        n=lens[k:k+512];total=n.sum()
        if not total:continue
        tri=np.repeat(np.arange(k,k+len(n)),n);offs=np.arange(total)-np.repeat(np.cumsum(n)-n,n)
        x=low[tri,0]+offs%wh[tri,0];y=low[tri,1]+offs//wh[tri,0]
        a,b,c=uv[tri,0],uv[tri,1],uv[tri,2]
        den=(b[:,1]-c[:,1])*(a[:,0]-c[:,0])+(c[:,0]-b[:,0])*(a[:,1]-c[:,1]);valid=np.abs(den)>1e-8
        den[~valid]=1
        l=((b[:,1]-c[:,1])*(x+.5-c[:,0])+(c[:,0]-b[:,0])*(y+.5-c[:,1]))/den
        m=((c[:,1]-a[:,1])*(x+.5-c[:,0])+(a[:,0]-c[:,0])*(y+.5-c[:,1]))/den
        ok=valid&(l>=0)&(m>=0)&(1-l-m>=0)&(zz[tri].min(1)>0)
        if ok.any():
            i=tri[ok];ll=l[ok];mm=m[ok]; val=1/(ll/zz[i,0]+mm/zz[i,1]+(1-ll-mm)/zz[i,2]); np.minimum.at(canvas,y[ok]*w+x[ok],val)
    return canvas.reshape(h,w)

def run():
    rows=read(HERE/'external-plan.json')['rows']; catalog={e['upstream']:e for e in read(HERE/'acquisition.json')['files']}
    (HERE/'masks').mkdir(exist_ok=True); out=[];review=[]
    for row in rows:
        lookup=lambda key:HERE/catalog[row[key]]['path']
        virt,as_built=mesh(lookup('canonical')),mesh(lookup('mesh'))
        ref,current=virt[2],as_built[2]; retained=len(ref&current)/len(current);removed=1-len(ref&current)/len(ref)
        # Require a genuine subset in the authors' own board coordinates. Mixed and relocated states are excluded.
        pure=bool(row['abnormal'] and retained>=.999 and removed>=.02)
        photo=Image.open(lookup('source')).convert('RGB'); original=catalog[row['source']]['original_size'];digest=catalog[row['source']]['git_blob']
        info=dict(**row,photo=catalog[row['source']]['path'],sha256=catalog[row['source']]['sha256'],pure_removal=pure,as_built_vertices_in_canonical=retained,canonical_vertices_removed=removed,mask=None)
        if pure:
            pose=read(lookup('pose'));camera=read(lookup('camera')); size=photo.size
            full=depth(virt,pose,camera,size,original); actual=depth(as_built,pose,camera,size,original)
            finite=np.isfinite(full); mask=np.zeros(full.shape,np.uint8); mask[finite]=actual[finite]>full[finite]+.002
            # One-pixel erosion removes raster seams while preserving physically visible loss.
            mask=cv2.erode(mask,np.ones((3,3),np.uint8)); artifact=HERE/'masks'/(digest+'.png');Image.fromarray(mask*255).save(artifact)
            info.update(mask=str(artifact.relative_to(HERE).as_posix()),mask_pixels=int(mask.sum()),mask_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),projected_canonical_pixels=int(finite.sum()))
            rgb=np.asarray(photo).copy()
            for target,color in [(np.uint8(np.isfinite(actual)),(53,187,249)),(mask,(240,65,55))]:
                contour,_=cv2.findContours(target,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(rgb,contour,-1,color,2)
            vert,horiz=np.where(finite); pad=24;crop=Image.fromarray(rgb).crop((max(0,horiz.min()-pad),max(0,vert.min()-pad),min(size[0],horiz.max()+pad),min(size[1],vert.max()+pad)))
            tile=Image.new('RGB',(335,270),'white');thumb=ImageOps.contain(crop,(330,225));tile.paste(thumb,((335-thumb.width)//2,8));ImageDraw.Draw(tile).text((5,240),f"{row['model']} | {Path(row['source']).stem} | visible missing: {int(mask.sum())} px",fill='black');review.append(tile)
        out.append(info)
    write(HERE/'withheld-labels.json',dict(policy='Exact metric coordinates in upstream OBJ. Vertices: require >=99.9% of measured vertices present in full CAD (0.1 mm rounding), >=2% normal vertices removed. Thus only strict part-removal geometry. 2 mm z difference and 1 pixel eroded. Derived evaluation mask, not annotated by the authors. Zero visible pixels counted as outside localization denominator and separately reported.',photos=out))
    if review:
        sheet=Image.new('RGB',(335*len(review),285),'white');draw=ImageDraw.Draw(sheet)
        for i,t in enumerate(review):sheet.paste(t,(i*335,0))
        draw.text((8,267),'Blue: as-built CAD outline | Red: missing surface projected on camera photo | ZEISS PIXIE CC BY 4.0',fill='black');sheet.save(HERE/'label-review.jpg',quality=91)
    print('Pure removals',len(review),[(r['model'],r.get('mask_pixels')) for r in out if r['pure_removal']])

if __name__=='__main__':run()
