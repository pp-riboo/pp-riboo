"""Shared architecture and exact preprocessing for the local research bundle."""
from torch import nn
from torchvision import models, transforms
from PIL import ImageOps

CLASSES=['normal','assembly_error']

def encoder():
    network=models.mobilenet_v3_small(weights=None)
    network.classifier=nn.Identity()
    return network

def head():
    return nn.Sequential(nn.Linear(576+22,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,2))

def preprocess():
    return transforms.Compose([
        transforms.Lambda(lambda im:ImageOps.pad(im.convert('RGB'),(224,224),color=(0,0,0))),
        transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225)),
    ])
