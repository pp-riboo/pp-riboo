"""Development diagnostics only; no changes to the already-selected recipe."""
from utils20 import *
from train_detector20 import measure
from detector20 import Detector,infer

def main():
 setup();rows=read(ROOT/'development-records.json');data=torch.load(ROOT/'cache/development.pt',weights_only=True);ids=[i for i,r in enumerate(rows) if r['split']=='dev'];x=data['images'][ids];target=F.interpolate(data['masks'][ids].float(),(256,256),mode='nearest');m=Detector().cuda().eval();m.load_state_dict(torch.load(R/'alignment_v19/results/detector.pt',weights_only=True,map_location='cpu')['state']);p=infer(m,F.interpolate(x.float(),(256,256),mode='bilinear',align_corners=False));before=measure(p,target);m.load_state_dict(torch.load(ROOT/'results/detector.pt',weights_only=True,map_location='cpu')['state']);p=F.interpolate(infer(m,x),(256,256),mode='bilinear',align_corners=False);after=measure(p,target,read(ROOT/'results/detector-selection.json')['threshold']);dump(ROOT/'results/development-detector-comparison.json',{'scope':'400development photos, not heldout benchmark','v19':before,'v20':after,'additional_model_selection':False});print('Development foreground',before,after,flush=True)

if __name__=='__main__':main()
