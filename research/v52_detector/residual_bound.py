"""Read-only diagnosis of the maximum possible score under the frozen residual bound."""
import math
from collections import defaultdict
from runtime52 import ROOT, read, write, sha, torch

def main():
    freeze=read(ROOT/"frozen.json")
    gate=freeze["policy"]["gate"]
    parent_min=math.log(gate/(1-gate))-3
    data=torch.load(ROOT/"rank-data.pt",map_location="cpu",weights_only=True)
    groups=defaultdict(lambda:dict(present=0,proposal_absent=0,positive_below_theoretical_bound=0,potentially_reachable=0))
    for r in read(ROOT/"rank-rows.json"):
        if not r["present"]:continue
        start,end=r["start"],r["end"]
        good=data["iou"][start:end]>=.5
        group=groups[r["role"]+"/"+r["domain"]]
        group["present"]+=1
        if not good.any():
            group["proposal_absent"]+=1
        elif float(data["x"][start:end,0][good].max())<=parent_min:
            group["positive_below_theoretical_bound"]+=1
        else:
            group["potentially_reachable"]+=1
    write(ROOT/"residual-bound.json",dict(gate=gate,necessary_v50_score=1/(1+math.exp(-parent_min)),groups=groups,
                formula="logit52 = logit50 + 3*tanh(residual/3). Necessary condition for acceptance is logit50 > logit(gate)-3.",
                model_sha256=sha(ROOT/"frozen.json"),diagnostic_only=True,test_read=False))
    print(groups["train/real_multi_assembly"],groups["selection/real_multi_assembly"])

if __name__=="__main__":
    main()

