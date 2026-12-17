"""One pair only. No training annotations or masks are supplied."""
import argparse,os,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from archive import LABELS,require,write
from runtime import check_host,gpu,own_lock,signature

def load(path):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
        require(im.width==im.height,'Use square, consistently framed RGB inputs')
        return np.array(im.resize((512,512),getattr(Image,'Resampling',Image).BILINEAR))

def export(pred,ref,q,out):
    import torch
    out.mkdir(parents=True,exist_ok=False)
    p=pred['logits'][0].softmax(0).cpu().tolist()
    idx=int(np.argmax(p))
    maps=pred['loc'][0].sigmoid().cpu().numpy()
    result=dict(prediction=LABELS[idx],type_scores=dict(zip(LABELS,p)),
                binary_error_score=float(pred['binary'][0].sigmoid()),grid=[32,32],image_size=[512,512])
    for k,m in zip(('correction','expected','actual'),maps):
        img=Image.fromarray(np.uint8(m*255)).resize((512,512),getattr(Image,'Resampling',Image).BILINEAR)
        img.save(out/(k+'.png'))
        result[k+'_peak']=float(m.max())
    y,x=np.unravel_index(maps[0].argmax(),(32,32))
    result['candidate_center_xy']=[int(x*16+8),int(y*16+8)] if idx!=0 and maps[0].max()>=.5 else None
    heat=np.asarray(Image.open(out/'correction.png')).astype('f')[:,:,None]/255
    overlay=(1-.75*heat)*q+.75*heat*np.array([255,40,5])
    Image.fromarray(np.hstack([ref,q,overlay.astype('uint8')])).save(out/'comparison.png')
    write(out/'prediction.json',result)
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser()
    for k in ('checkpoint','reference','query','output'):p.add_argument(k,type=Path)
    p.add_argument('--shared',action='store_true',default=os.getenv('ALLOW_SHARED_GPU')=='1')
    a=p.parse_args()
    check_host();lock=own_lock()
    import torch
    from model import Detector,backbone
    ref,q=load(a.reference),load(a.query)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    require(ck['config']['signature']==signature(),'Checkpoint does not match this version')
    device=gpu(a.shared)
    net=Detector(backbone(),ck['config']['settings']['blocks'])
    net.restore(ck['model'])
    net.eval().to(device)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        out=net(torch.from_numpy(np.stack([ref,q])[None]).to(device))
    export(out,ref,q,a.output)

if __name__=='__main__':main()
