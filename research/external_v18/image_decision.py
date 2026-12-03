from experiment import *
NAMES=[f'channel{ch}_{stat}' for ch in range(9) for stat in ['mean','std','q90','top46','smooth_top46','area3']]

@torch.inference_mode()
def describe(x,v):
    out=[];smooth=F.avg_pool2d(x,3,1,1)
    for a,sm,valid in zip(x,smooth,v):
        mask=valid.flatten()>.5;values=a.flatten(1)[:,mask];ss=sm.flatten(1)[:,mask]
        if values.shape[1]==0:out.append(torch.zeros(54,device=x.device));continue
        k=min(46,values.shape[1]);stats=torch.stack((values.mean(1),values.std(1,unbiased=False),torch.quantile(values,.9,dim=1),values.topk(k,dim=1).values.mean(1),ss.topk(k,dim=1).values.mean(1),(values>3).float().mean(1)),dim=1);out.append(stats.flatten())
    return torch.stack(out)

def relative(raw,cal,pool):
    center=cal.median(0).values;scale=((torch.quantile(cal,.75,dim=0)-torch.quantile(cal,.25,dim=0))/1.349);scale=(.5*scale.square()+.5*pool.square()+.05**2).sqrt();return torch.cat((raw,((raw-center)/scale).clamp(-3,3)),1)

def image_input(bundle,raw):
    x=relative(raw,bundle['normal_features'],bundle['pooled_scale']);return ((x-bundle['center'])/bundle['scale']).clamp(-6,6)

def predict_image(bundle,raw):
    x=image_input(bundle,raw).cuda().double();return (x@bundle['weight'].cuda().double()+bundle['bias'].cuda().double()).cpu()
