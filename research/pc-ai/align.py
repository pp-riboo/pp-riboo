"""Alignment only. No detector checkpoint, Bindings, Peel35, or personal references."""
import argparse,sys,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parent))
import raster
from batch import setup

def boot(core,portable=True):
    c=setup(core)
    if portable:c.worker23=lambda:raster
    c.initialize37()
    if not c.torch.cuda.is_available():raise RuntimeError('CUDA required')
    opt=c.RFDETRSegSmallConfig(num_classes=1,group_detr=3,device='cpu',pretrain_weights=None)
    model=c.build_model_from_config(opt,c.SegmentationTrainConfig(dataset_dir='.',output_dir='.'))
    def load(m,k):
        m.load_state_dict(c.load_file(str(c.BASE/'weights'/(k+'.safetensors'))),strict=True)
        return m.eval().requires_grad_(False).cuda()
    return c,c.NS(net=load(model,'camera'),branch=load(c.Surface28(),'surface'))

def estimate(c,vision,g,rgb):
    frame,meta=c.canvas28(rgb)
    obs=c.see37(frame[None],vision)
    q=c.fit38(g,frame[None],obs)
    support=float(c.confidence34(q)[0])
    R,T,f=[q[k][0,0] for k in ('rot','t','focal')]
    ref,owner,depth=raster.project(g,R,T,f)
    x,y=meta['offset'];w,h=meta['dimensions']
    sx,sy=meta['scale']
    K=[[float(192*f/sx),0,(192-x)/sx],[0,float(192*f/sy),(192-y)/sy],[0,0,1]]
    result=dict(R=R.tolist(),T=T.tolist(),f=float(f),K=K,letterbox=meta,support=support,
        quality=q['quality'][0].tolist(),retake=bool(support<c.COMPARE38['minimum_pose'] or not owner.any()),
        alternatives=[dict(R=r.tolist(),T=t.tolist(),f=float(v)) for r,t,v in zip(q['rot'][0,1:],q['t'][0,1:],q['focal'][0,1:])])
    return result,ref,owner,depth

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('core');p.add_argument('image');p.add_argument('out',type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--stage');group.add_argument('--cad')
    p.add_argument('--windows',action='store_true')
    a=p.parse_args()
    c,vision=boot(a.core,not a.windows)
    if a.cad:
        with np.load(a.cad,allow_pickle=False) as v:g=c.NS(**dict(v))
    else:
        if a.stage not in c.cfg['stages']:raise ValueError('stage')
        g=c.model37(a.stage)
    with Image.open(a.image) as im:
        if im.width*im.height>34000000:raise ValueError('input too large')
        rgb=np.array(ImageOps.exif_transpose(im).convert('RGB'))
    start=time.perf_counter()
    r,ref,owner,depth=estimate(c,vision,g,rgb)
    r['ms']=round(1000*(time.perf_counter()-start),1)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'pose.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    Image.fromarray(ref).save(a.out/'reference384.png')
    m=r['letterbox'];x,y=m['offset'];w,h=m['dimensions']
    Image.fromarray(ref[y:y+h,x:x+w]).resize((rgb.shape[1],rgb.shape[0])).save(a.out/'reference.png')
    np.savez_compressed(a.out/'maps.npz',owner=owner,depth=depth)
    for i,v in enumerate(r['alternatives'],2):
        try:
            other,_,_=raster.project(g,np.array(v['R']),np.array(v['T']),v['f'])
            Image.fromarray(other).save(a.out/('candidate%d.png'%i))
        except ValueError:print('unprojectable alternative',i)
    print('RETAKE' if r['retake'] else 'HYPOTHESIS', r['support'],r['ms'])
