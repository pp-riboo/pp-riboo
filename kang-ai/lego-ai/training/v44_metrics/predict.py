"""Offline inference on a 512x512 reference and query, in that order."""
import argparse,json,os
os.environ['HF_HUB_OFFLINE']='1'
import torch
from PIL import Image
import numpy as np
from model import Compare,backbone
from archive import require,MODEL,REV

def image(path):
    with Image.open(path) as im:
        require(im.size==(512,512),'Expected 512x512 RGB')
        return np.array(im.convert('RGB'))

def main():
    p=argparse.ArgumentParser()
    for name in ('best_pt','reference','query'):p.add_argument(name)
    a=p.parse_args()
    ck=torch.load(a.best_pt,map_location='cpu',weights_only=True)
    require(ck['config']['model']==MODEL and ck['config']['revision']==REV,'Encoder mismatch')
    net=Compare(backbone()).eval()
    net.restore(ck['model'])
    rgb=torch.from_numpy(np.stack([image(a.reference),image(a.query)]))[None]
    with torch.inference_mode():score=net(rgb).sigmoid().item()
    threshold=float(ck['threshold'])
    print(json.dumps(dict(result='error' if score>=threshold else 'normal',error_score=score,threshold=threshold)))
if __name__=='__main__':main()
