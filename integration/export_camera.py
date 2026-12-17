"""Reconstruct the camera front end for the single-frame camera-r3 contract."""
from pathlib import Path
import sys, argparse, hashlib, json
def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise RuntimeError('Unexpected input: '+path.name)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('core',type=Path,help='Verified Riboo-Team-v1/Core directory')
    p.add_argument('out',type=Path,help='New features.ts file')
    a=p.parse_args()
    core=a.core.resolve()
    if a.out.exists():raise FileExistsError(a.out.name)
    known=json.loads(Path(__file__).with_name('camera_inputs.json').read_bytes())
    for n,h in known.items():check(core/n,h)
    sys.path.insert(0,str(core))
    import core92 as c
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('Need BF16 CUDA')
    opt=c.RFDETRSegSmallConfig(num_classes=1,group_detr=3,device='cpu',pretrain_weights=None)
    def load(net,key):
        net.load_state_dict(c.load_file(str(core/'weights'/(key+'.safetensors'))),strict=True)
        return net.eval().requires_grad_(False).cuda()
    class Features(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net=load(c.build_model_from_config(opt,c.SegmentationTrainConfig(dataset_dir='.',output_dir='.')),'camera')
            self.branch=load(c.Surface28(),'surface')
        def forward(self,x):
            return c.pred28(self,x,True)
    with torch.no_grad(), torch.jit.optimized_execution(False):
        torch.manual_seed(127)
        net=Features().eval()
        seed=torch.rand(1,3,384,384,device='cuda')
        frozen=torch.jit.trace(net,seed,check_trace=False,strict=True).eval()
        import io
        buf=io.BytesIO()
        torch.jit.save(frozen,buf)
        restored=torch.jit.load(io.BytesIO(buf.getvalue()),map_location='cuda:0').eval()
        from PIL import Image
        import numpy as np
        tests=[seed,torch.zeros_like(seed),torch.rand_like(seed)]
        for src in sorted((core/'demo').glob('*.png')):
            im=np.asarray(Image.open(src).convert('RGB'))
            tests.append(c.image28(np.stack([c.canvas28(im)[0]])))
        for x in tests:
            expected=net(x)
            got=restored(x)
            assert got.shape==(1,8,192,192) and torch.isfinite(got).all()
            print('max abs error:',(expected-got).abs().max().item())
            torch.testing.assert_close(got,expected,rtol=1.e-3,atol=1.e-4)
        with a.out.open('xb') as f:f.write(buf.getvalue())
        print('verified camera only',len(buf.getvalue()))
if __name__=='__main__':main()
