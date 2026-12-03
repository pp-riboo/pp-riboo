"""Pose-neighbour normal feature residuals; preserve local missing evidence."""
import importlib.util
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
base=module('car36_residual_base',ROOT/'research/multiview_v29/core.py')
previous=module('car36_encoder',ROOT/'research/car_v33/core.py')
encoder=previous.encoder
encode_image=base.encode_image
Net=base.Net
def residual(features,bank,device):
    zero=torch.zeros(3,40,40,dtype=torch.float16)
    q=dict(features=features,rgb=zero);refs=[dict(features=f,rgb=zero) for f in bank]
    # RGB residual channels are deliberately zero: photo lighting must not directly
    # become evidence of a missing physical part.
    return base.residual(q,refs,3,device)
