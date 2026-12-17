"""Local audit for the published 31146 R3 and V5 files. No downloads or network calls."""
from pathlib import Path
import sys,json,hashlib
base=Path(__file__).resolve().parents[1]
ai=base/'kang-ai/lego-ai'
def verify_hashes():
    sums=json.loads((base/'integration/weights96.json').read_bytes())
    for name,digest in sums.items():
        path=ai/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Unexpected content: '+name)
    print('OK',len(sums),'V5 and camera files')
def main():
    verify_hashes()
    import torch
    sys.path.insert(0,str(ai/'training/v5_binary'))
    from model5 import MODEL,REV
    from data5 import split,code_hash
    split()
    ck=torch.load(ai/'results/v5_binary/b68a7128c2cb_m4/best.pt',map_location='cpu',weights_only=True)
    cfg=ck['config']
    if not (cfg['experiment']=='v5_binary' and cfg['model']==MODEL and cfg['revision']==REV
            and cfg['manifest']=='b68a7128c2cb254fd8993f811c56ec503f9e25c8f400ddcf9710d3aa3906f859'
            and cfg['code']==code_hash() and cfg['input_order']==['aligned_normal_CAD','query']
            and ck['entry']['epoch']==25 and ck['threshold']==0.47):
        raise ValueError('V5 checkpoint and server do not match')
    if len(ck['model'])!=44 or not all(torch.isfinite(t).all() for t in ck['model'].values()):
        raise ValueError('Invalid weights')
    print('OK V5 worker contract (epoch 25, threshold 0.47), 44 tensors, 136 train / 24 validation products')
    if '--camera' in sys.argv:
        if not torch.cuda.is_available(): raise RuntimeError('CUDA is required for camera check')
        with torch.inference_mode(),torch.jit.optimized_execution(False):
            m=torch.jit.load(str(ai/'service/v5/camera-r3/features.ts'),map_location='cuda:0').eval()
            output=m(torch.zeros(1,3,384,384,device='cuda'))
            if tuple(output.shape)!=(1,8,192,192) or not torch.isfinite(output).all():raise ValueError('Invalid camera response')
            print('OK R3 CUDA output, 1 x 8 x 192 x 192')
    if '--backbone' in sys.argv:
        from model5 import Compare,backbone
        net=Compare(backbone())
        net.restore(ck['model'])
        print('OK local DINOv3 backbone and V5 head loaded')
if __name__=='__main__':main()
