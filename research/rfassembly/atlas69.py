"""Fast global geometric support for *candidate selection*. A fixed 3D view bank independent of any photographs."""
from source67 import *
from search36 import (NS,f29,torch,F,rotations29,project29,square29,zbuffer29,pigment36,fields29,samples29,
                      imagefields36,SEARCH36,tilt29,translation29,diverse29,tensors29)
from books37 import book37,model37
from look23 import basis23
from query37 import initialize37
from functools import lru_cache
K=P/'v69/atlas'
CFG=dict(SEARCH36,focus=2.4,width=24,n=18000,dirs=120,tilts=8,azi=24,elev=[5,16,28,42,61,80],roll=[-12,0,12])
def rules69():
    return dict(manual=filehash(P/'v37/manual.json'),sources=src('atlas69','books37','geometry29','search36','coarse29'),config=CFG,
                design='Quantized 3D silhouettes, normals, edges and colors. Full rotation sampling plus dense upright poses. No images or annotations used. Keep separate from exact 37 search.')
def angles69():
    base=rotations29(CFG['dirs'],CFG['tilts'])
    upright=f29(np.stack([basis23(a,-e,u).T for e in CFG['elev']for a in np.arange(CFG['azi'])*(360./CFG['azi'])for u in CFG['roll']]))
    return torch.cat([base,upright])
@torch.inference_mode()
def generate():
    initialize37();save(K/'setup.json',rules69());rot=angles69()
    history={};t=time.perf_counter()
    for i,stage in enumerate(book37('build')):
        path=K/(stage+'.npy')
        if not path.is_file():
            geom=model37(stage);model=samples29(geom)
            vec=[]
            for r in rot.split(96):
                tr=f29([0,0,CFG['initial_distance']]).expand(len(r),3)
                uv,_=project29(model.hull,r,tr,CFG['focus'])
                rect=square29(uv);rect[:,2]*=CFG['extent']
                z=zbuffer29(model,r,tr,rect,CFG['width'],limit=CFG['n'],focal=CFG['focus'],paint=True)
                m,n,edge=fields29(z[:,:5])
                c=pigment36(z[:,5:])*m
                feat=torch.cat([m,n,edge,c],1)
                vec.append((feat*127).clip(-127,127).round().to(torch.int8))
            data=torch.cat(vec).cpu().numpy()
            buf=io.BytesIO();np.save(buf,data,allow_pickle=False)
            write(path,buf.getvalue())
        history[stage]=filehash(path)
        if i%16==15:print(i+1,len(rot),round(time.perf_counter()-t),'s',flush=True)
    save(K/'locked.json',dict(settings=filehash(K/'setup.json'),files=history,n=len(rot)))
if __name__=='__main__':generate()
