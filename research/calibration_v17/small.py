from common import *

def small_features(x,mask):
    keep=mask>.5;masked=x.masked_fill(~keep,-100.);peak=masked.flatten(2).max(2).values;top=masked.flatten(2).topk(8,dim=2).values.clamp_min(-3).mean(2);parts=[peak,top]
    for k in [2,4]:
        count=F.avg_pool2d(mask,k,1);avg=F.avg_pool2d(x*mask,k,1)/count.clamp_min(.25);avg=avg.masked_fill(count<.5,-100);parts.append(avg.flatten(2).max(2).values)
    return torch.stack(parts,2).flatten(1).clamp_min(-3)
