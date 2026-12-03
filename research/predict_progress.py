"""Offline research demo only: this value cannot approve a fold or diagnose an error."""
from pathlib import Path
import argparse
import json
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parent

def predict(image_path:Path, checkpoint:Path)->dict:
    torch.set_num_threads(4)
    data=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if data['metadata']['release_status']!='research_only_not_for_approval':
        raise ValueError('Unexpected model release status')
    model=models.mobilenet_v3_small(weights=None)
    model.classifier=nn.Identity();model.load_state_dict(data['backbone']);model.eval()
    head=nn.Sequential(nn.Linear(576,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,1),nn.Sigmoid())
    head.load_state_dict(data['head']);head.eval()
    preprocess=transforms.Compose([
        transforms.Lambda(lambda im:ImageOps.pad(im.convert('RGB'),(224,224),color=(0,0,0))),
        transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225)),
    ])
    with Image.open(image_path) as image, torch.inference_mode():
        feature=model(preprocess(image).unsqueeze(0))
        progress=head((feature-data['feature_mean'])/data['feature_std']).item()
    return {'source':'research_model','target':'relative_normal_demonstration_progress',
            'estimated_progress':progress,'can_advance':False,'correctness':None,
            'warning':'Not a work-specific stage or error detector; never use for approval.'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'results/progress-baseline/research-progress-mobilenetv3.pt')
    args=parser.parse_args();print(json.dumps(predict(args.image,args.checkpoint),indent=2))

if __name__=='__main__':main()
