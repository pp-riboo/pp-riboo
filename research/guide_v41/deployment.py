import math
from data import *
from baseline import Net as Base
from model import Net
def blend(candidate,baseline,lock):
 p=(1-lock['alpha'])*baseline+lock['alpha']*candidate;p[:,1]*=math.exp(lock['missing_bias']);return p/p.sum(1,keepdim=True)
def baseline_model():
 ck=torch.load(ROOT/'research/guide_v40/results/model.pt',weights_only=True);assert sha(ROOT/'research/guide_v40/results/model.pt')==read(OUT/'precommit.json')['parent_sha256'];m=Base(len(ck['keys'])).cuda().eval();m.load_state_dict(ck['state']);return m
