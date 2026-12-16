"""Only use on a generated dev/0000 directory. Read pose labels after inference."""
import sys,json
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from align import boot,estimate
from types import SimpleNamespace
def uv(x,r,t,f):
    a=x@r+t
    return (1+f*a[:,:2]/a[:,2:])*192
def validate(core,dev,cad,out):
    c,v=boot(core)
    with np.load(cad,allow_pickle=False) as a:g=SimpleNamespace(**dict(a))
    rows=[]
    for d in sorted(Path(dev).glob('dev-0000-*')):
        for name in ('normal','query'):
            with Image.open(d/(name+'.png')) as im:
                r,_,mask,_=estimate(c,v,g,np.array(im.convert('RGB')))
            rows.append((d,name,r,mask))
    if not rows:raise ValueError('requires generated dev/0000 pairs')
    report=[]
    for d,name,r,mask in rows:
        with np.load(d/'masks.npz',allow_pickle=False) as a:
            R,T,f,ideal=a['camera'],a['offset'],a['lens'],a['truth']
        rot=np.degrees(np.arccos(np.clip((np.trace(R.T@r['R'])-1)*.5,-1,1)))
        px=np.median(np.linalg.norm(uv(g.x,R,T,f)-uv(g.x,r['R'],r['T'],r['f']),axis=1))
        iou=float(np.sum((mask==ideal)&(mask>0))/max(1,np.sum((mask>0)|(ideal>0))))
        report.append(dict(pair=d.name,view=name,retake=r['retake'],support=r['support'],angle_deg=float(rot),median_vertex_px=float(px),id_iou=iou))
    with Path(out).open('x') as w:json.dump(report,w,indent=1)
    print('Dev frames',len(report))
if __name__=='__main__':validate(*sys.argv[1:])
