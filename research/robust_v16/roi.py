from image_decision import describe
from experiment import *
from geometry import cv2

def region(query,reference,registration,valid):
    matrix=np.array(registration['matrix'],dtype=np.float32);matrix[:,2]/=4
    warped=cv2.warpAffine(reference.numpy().reshape(96,96),matrix,(96,96),flags=cv2.INTER_LINEAR);q=query.reshape(1,1,96,96).float();rr=torch.from_numpy(warped)[None,None];union=F.max_pool2d(((q>.35)|(rr>.35)).float(),5,1,2)[0]*valid;fraction=float(union.sum()/valid.sum().clamp_min(1));fallback=fraction<.01 or fraction>.90
    return valid.clone() if fallback else union,{'foreground_fraction':fraction,'fallback':fallback}

def roi_describe(x,valid,mask):
    fg=describe(x,mask);bg=describe(x,valid*(1-mask));fraction=(mask.sum((1,2,3))/valid.sum((1,2,3)).clamp_min(1))[:,None];return torch.cat((fg,fg-bg,fraction),1)

def centered(raw,cal,pool):
    mean=cal.mean(0);spread=(torch.quantile(cal,.75,dim=0)-torch.quantile(cal,.25,dim=0))/1.349;scale=(.5*spread.square()+.5*pool.square()+.05**2).sqrt();z=((raw-mean)/scale).clamp(-5,5);normal=((cal-mean)/scale).clamp(-5,5);return z-normal.mean(0)

def classify(bundle,raw,cal=None):
    cal=bundle['normal_features'] if cal is None else cal;x=(centered(raw,cal,bundle['pooled_scale'])/bundle['scale']).clamp(-6,6);return (x.cuda().double()@bundle['weight'].cuda()+bundle['bias'].cuda()).cpu()

def choose_recall(y,s):
    best=None
    for t in torch.unique(torch.cat((s.cpu().float(),torch.tensor([0.,.5,1.])))).tolist():
        m=metrics(y,s,t);m['f1']=2*m['hits']/max(1,m['hits']+m['missing']+m['false_alarms'])
        if m['recall']<.7-1e-9:continue
        key=(-m['false_positive_rate'],m['f1'],t)
        if best is None or key>best[0]:best=(key,m)
    return best[1]
