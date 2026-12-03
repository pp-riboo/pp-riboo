"""Stabilized image classifier and development-only decision threshold selection."""
from common import *
from model import auc
from aggregation import FEATURE_NAMES

def stable_condition(raw,cal,pooled_scale,leave_one_out=False):
    def relative(value,support):
        center=torch.quantile(support,.5,dim=0);scale=(torch.quantile(support,.75,dim=0)-torch.quantile(support,.25,dim=0))/1.349
        scale=(.5*scale.square()+.5*pooled_scale.square()+.05**2).sqrt()
        return ((value-center)/scale).clamp(-3,3)
    if leave_one_out:
        assert len(raw)==len(cal)
        z=torch.stack([relative(r,torch.cat((cal[:i],cal[i+1:]))) for i,r in enumerate(raw)])
    else:z=relative(raw,cal)
    return torch.cat((raw,z),dim=1)

class DecisionHead(torch.nn.Module):
    def __init__(self,kind):
        super().__init__();n=len(FEATURE_NAMES)*2
        layers=[torch.nn.Dropout(.15)]
        layers.extend([torch.nn.Linear(n,1)] if kind=='linear' else [torch.nn.Linear(n,8),torch.nn.SiLU(),torch.nn.Linear(8,1)])
        self.net=torch.nn.Sequential(*layers)
    def forward(self,x):return self.net(x).flatten()

def group_weights(labels,groups):
    w=torch.zeros(len(labels))
    for label in [0,1]:
        cats=sorted({g for g,y in zip(groups,labels) if int(y)==label})
        for cat in cats:
            mask=torch.tensor([g==cat and int(y)==label for g,y in zip(groups,labels)]);w[mask]=1/(2*len(cats)*int(mask.sum()))
    return w

def metrics(y,s,threshold):
    y=torch.as_tensor(y).cpu().long();s=torch.as_tensor(s).cpu();p=s>threshold;m=binary(y,p);tp=m['hits'];fn=m['missing']-tp;fp=m['false_alarms']
    m.update(recall=tp/max(1,m['missing']),precision=tp/max(1,tp+fp),false_positive_rate=fp/max(1,m['normal']),f2=5*tp/max(1,5*tp+4*fn+fp),threshold=float(threshold));return m

def choose_threshold(y,s):
    y=torch.as_tensor(y).cpu();s=torch.as_tensor(s).cpu();best=None
    candidates=torch.unique(torch.cat((s,torch.tensor([0.,.5,1.])))).sort().values.tolist()
    for t in candidates:
        m=metrics(y,s,t)
        if m['false_positive_rate']>.2+1e-8:continue
        key=(m['f2'],-m['false_positive_rate'],t)
        if best is None or key>best[0]:best=(key,m)
    assert best is not None
    return best[1]

@torch.inference_mode()
def score(bundle,raw,device='cuda',cal=None,leave_one_out=False):
    cal=bundle['normal_features'] if cal is None else cal
    inp=stable_condition(raw,cal,bundle['pooled_normal_scale'],leave_one_out)
    inp=((inp-bundle['training_center'])/bundle['training_scale']).clamp(-6,6).to(device)
    model=DecisionHead(bundle['kind']).to(device).eval();model.load_state_dict(bundle['state']);return model(inp).sigmoid().cpu()

def aggregate(rows):
    y=[r['label'] for r in rows];p=[r['raw_error'] for r in rows];m=metrics(y,torch.tensor(p).float(),.5);m.pop('threshold')
    values=[]
    for c in sorted({r['category'] for r in rows}):
        rs=[r for r in rows if r['category']==c]
        if len({r['label'] for r in rs})==2:values.append(auc([r['label'] for r in rs],[r['score'] for r in rs]))
    m['category_mean_auc']=float(np.mean(values)) if values else None;return m
