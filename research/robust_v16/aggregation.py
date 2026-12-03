"""Image decision features independent of missing-region ground truth."""
from common import *
from geometry import descriptor,cv2,SIZE

STAT_NAMES=['mean','std','q90','q99','top23','area50','area80','component50','component80','logit_mean','logit_std']
FEATURE_NAMES=[region+'_'+name for region in ['all','support','outside','unaligned'] for name in STAT_NAMES]+['alignment_success','match_log','inlier_ratio','coverage','valid_fraction','residual','displacement','scale_min','scale_max','support_fraction']+[f'residual_group_{i}' for i in range(7)]

def support_mask(reference,registration):
    points=descriptor(reference)['points'];mask=np.zeros((SIZE,SIZE),np.uint8)
    if len(points)>=3:cv2.fillConvexPoly(mask,cv2.convexHull(points).astype(np.int32),1)
    else:cv2.ellipse(mask,(192,192),(150,150),0,0,360,1,-1)
    mask=cv2.dilate(mask,np.ones((17,17),np.uint8))
    mask=cv2.warpAffine(mask,np.asarray(registration['matrix'],np.float64),(SIZE,SIZE),flags=cv2.INTER_NEAREST)
    return cv2.resize(mask,(48,48),interpolation=cv2.INTER_NEAREST).astype(bool)

def region_stats(p,region):
    values=p[region]
    if len(values)==0:return [0.]*len(STAT_NAMES)
    logit=np.log(np.clip(values,1e-4,1-1e-4)/(1-np.clip(values,1e-4,1-1e-4)))/10
    components=[]
    for threshold in [.5,.8]:
        count,_,stats,_=cv2.connectedComponentsWithStats(((p>threshold)&region).astype(np.uint8),connectivity=8)
        components.append(float(stats[1:,cv2.CC_STAT_AREA].max()/len(values)) if count>1 else 0.)
    return [float(values.mean()),float(values.std()),float(np.quantile(values,.9)),float(np.quantile(values,.99)),float(np.sort(values)[-min(23,len(values)):].mean()),float((values>.5).mean()),float((values>.8).mean()),*components,float(logit.mean()),float(logit.std())]

def feature_vector(p,u,x,support,registration):
    p=np.asarray(p,dtype=np.float32).reshape(48,48);u=np.asarray(u,dtype=np.float32).reshape(48,48)
    valid=x[-1].numpy()>.5;support=support&valid
    values=[]
    for a,region in [(p,valid),(p,support),(p,valid&~support),(u,np.ones_like(valid))]:values.extend(region_stats(a,region))
    a=registration;m=np.asarray(a['matrix']);singular=np.linalg.svd(m[:,:2],compute_uv=False)
    values.extend([float(a['success']),float(np.log1p(a['matches'])/7),a.get('inlier_ratio',a['inliers']/max(1,a['matches'])),a.get('coverage',0.),float(valid.mean()),min(1.,a.get('median_error_after_px',3.)/3),min(2.,a.get('median_error_before_px',0.)/384),float(singular.min()),float(singular.max()),float(support.mean())])
    # Distances from frozen representations, independent of the learned pixel map.
    for start,end in [(0,64),(64,69),(69,197),(197,202),(202,458),(458,463),(466,470)]:
        values.append(float(x[start:end].float()[:,valid].mean()) if valid.any() else 0.)
    assert len(values)==len(FEATURE_NAMES) and np.isfinite(values).all()
    return torch.tensor(values,dtype=torch.float32)

def normal_stats(cal):
    center=torch.quantile(cal,.5,dim=0);scale=((torch.quantile(cal,.75,dim=0)-torch.quantile(cal,.25,dim=0))/1.349).clamp_min(.03)
    return center,scale

def condition(raw,cal,leave_one_out=False):
    if leave_one_out:
        assert len(raw)==len(cal)
        z=[]
        for i,r in enumerate(raw):
            c,s=normal_stats(torch.cat((cal[:i],cal[i+1:])));z.append(((r-c)/s).clamp(-5,5))
        z=torch.stack(z)
    else:
        c,s=normal_stats(cal);z=((raw-c)/s).clamp(-5,5)
    return torch.cat((raw,z),dim=1)

class ImageHead(torch.nn.Module):
    def __init__(self,kind):
        super().__init__();n=len(FEATURE_NAMES)*2
        self.net=torch.nn.Linear(n,1) if kind=='linear' else torch.nn.Sequential(torch.nn.Linear(n,16),torch.nn.SiLU(),torch.nn.Linear(16,1))
    def forward(self,x):return self.net(x).flatten()

@torch.inference_mode()
def classify(bundle,raw,device='cuda',leave_one_out=False):
    model=ImageHead(bundle['kind']).to(device).eval();model.load_state_dict(bundle['state'])
    inp=condition(raw,bundle['normal_features'],leave_one_out).to(device)
    inp=((inp-bundle['training_center'].to(device))/bundle['training_scale'].to(device)).clamp(-8,8)
    return model(inp).sigmoid().cpu()
