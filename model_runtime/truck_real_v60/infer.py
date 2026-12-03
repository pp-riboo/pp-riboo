"""Offline experimental 31146 inference. No photos, telemetry, or network requests."""
import argparse, copy, hashlib, json, os, sys
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'vendor'))
from dinov2.hub.backbones import dinov2_vits14_reg
from crop import object_crop

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class LowRankProjection(nn.Module):
    def __init__(self,original):
        super().__init__();self.original=original;self.down=nn.Linear(original.in_features,8,bias=False);self.up=nn.Linear(8,original.out_features,bias=False)
    def forward(self,x):return self.original(x)+self.up(self.down(x))

class Head(nn.Module):
    def __init__(self,base,tune):
        super().__init__();self.block=copy.deepcopy(base.blocks[-1]);self.norm=copy.deepcopy(base.norm)
        if tune:self.block.attn.qkv=LowRankProjection(self.block.attn.qkv)
        self.head=nn.Linear(768,1)
    def forward(self,x):
        z=self.norm(self.block(x.float()))
        return self.head(torch.cat((z[:,0],z[:,5:].mean(1)),1)).flatten()

def pixels(image):
    tile=ImageOps.contain(image.convert('RGB'),(156,156),Image.Resampling.LANCZOS)
    frame=Image.new('RGB',(168,168),(167,167,167));frame.paste(tile,((168-tile.width)//2,(168-tile.height)//2))
    return torch.from_numpy(np.asarray(frame).copy()).permute(2,0,1)

class Predictor:
    def __init__(self,device=None):
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.config=json.loads((HERE/'model.json').read_text())
        for filename,key in [('backbone.pt','backbone_sha256'),('heads.pt','heads_sha256')]:
            if digest(HERE/filename)!=self.config[key]:raise ValueError('Model checksum mismatch')
        self.base=dinov2_vits14_reg(pretrained=False).eval().to(self.device)
        self.base.load_state_dict(torch.load(HERE/'backbone.pt',map_location=self.device,weights_only=True))
        states=torch.load(HERE/'heads.pt',map_location=self.device,weights_only=True)
        self.heads={}
        for name,weights in states.items():
            tune=name.startswith('lora');head=Head(self.base,tune).to(self.device).eval()
            expected={'head.weight','head.bias'}|({'block.attn.qkv.down.weight','block.attn.qkv.up.weight'} if tune else set())
            if set(weights)!=expected:raise ValueError('Unexpected adapter tensors')
            missing,unexpected=head.load_state_dict(weights,strict=False)
            if unexpected or any(n in expected for n in missing):raise ValueError('Invalid adapter')
            self.heads[name]=head
    @torch.inference_mode()
    def scores(self,image,already_cropped=False):
        crop=image.convert('RGB') if already_cropped else object_crop(image)[0]
        x=pixels(crop)[None].to(self.device).float()/255
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None]
        x=self.base.prepare_tokens_with_masks((x-mean)/std)
        for block in self.base.blocks[:-1]:x=block(x)
        return {name:float(head(x).sigmoid()[0]) for name,head in self.heads.items()}
    def predict(self,image):
        scores=self.scores(image);score=sum(scores[n] for n in self.config['ensemble'])/len(self.config['ensemble'])
        return dict(source='model',model_version=self.config['model_version'],model_key=self.config['model_key'],category='uncertain',
                    error_score=score,score_kind='uncalibrated_binary_probability',reason='실사진 참고 모델입니다. 단계·오류 부품을 특정하지 못해 조립 승인은 보류합니다.',
                    can_advance=False,real_photo_validated=False,correction=None,bbox=None,part_matches=[])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['assist','self-test']);parser.add_argument('--image',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--key');parser.add_argument('--device',choices=['cpu','cuda']);args=parser.parse_args()
    model=Predictor(args.device)
    if args.mode=='self-test':
        # A generated array checks execution only, never recognition accuracy.
        scores=model.scores(Image.new('RGB',(128,128),(130,130,130)),already_cropped=True)
        print(json.dumps({'loaded':True,'finite_outputs':all(np.isfinite(v) for v in scores.values()),'network_required':False,'accuracy_test':False}));return
    if args.key and args.key!=model.config['model_key']:raise ValueError('Unsupported model key')
    with Image.open(args.image) as image:
        if image.width*image.height>64_000_000:raise ValueError('Image too large')
        result=model.predict(image)
    if args.output:args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    else:print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
