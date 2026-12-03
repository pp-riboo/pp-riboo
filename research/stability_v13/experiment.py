from common import *
from network import Head,loss_fn,gradient_mix,calibrated,image_score,restore
from decision import aggregate,metrics,group_weights
V12=R/'preservation_v12'
SEEDS=[20261128,20261129,20261130]
ARMS=['baseline','stable_cnn','convex']

class Cache:
    def __init__(self):
        self.x=torch.load(V12/'cache/cycle/cycle.pt',weights_only=True);self.t=torch.load(V12/'cache/targets.pt',weights_only=True);self.rows=read(V12/'cache/records.json');self.align=read(V12/'cache/alignments.json');self.cats=sorted({r['category'] for r in self.rows if r['domain']=='real'});self.y=torch.tensor([r['label'] for r in self.rows]).float()
    def ids(self,cat,role):return [i for i,r in enumerate(self.rows) if r['domain']=='real' and r['category']==cat and r['role']==role]
    def inputs(self,ids):return self.x[ids].cuda().float(),self.t['valid'][ids].cuda(),self.t['mask'][ids].cuda()

class ConvexHead(torch.nn.Module):
    def __init__(self):super().__init__();self.linear=torch.nn.Conv2d(18,1,1)
    def forward(self,x):return self.linear(torch.cat((x,F.avg_pool2d(x,3,1,1)),1))

def make(arm):return ConvexHead() if arm=='convex' else Head()

def stable_loss(logits,t,v,y):
    pos=(t*v).sum((1,2,3));neg=((1-t)*v).sum((1,2,3));pw=(neg/pos.clamp_min(1)).clamp(1,10)[:,None,None,None];b=F.binary_cross_entropy_with_logits(logits,t,reduction='none',pos_weight=pw);pixel=((b*v).sum((1,2,3))/v.sum((1,2,3)).clamp_min(1)).mean();p=logits.sigmoid()*v;dice=1-(2*(p*t).sum((1,2,3))+1)/((p+t*v).sum((1,2,3))+1);positive=y.bool();dl=dice[positive].mean() if positive.any() else logits.sum()*0;hard=(F.softplus(logits)*v).flatten(1).topk(46,dim=1).values.mean(1);nl=hard[~positive].mean() if (~positive).any() else logits.sum()*0
    return pixel+.25*dl+.1*F.binary_cross_entropy(image_score(p).clamp(1e-5,1-1e-5),y)+.5*nl

@torch.inference_mode()
def evaluate(m,c,ids):
    m.eval();ps=[]
    for j in range(0,len(ids),16):
        x,v,_=c.inputs(ids[j:j+16]);ps.append((m(x).sigmoid()*v).cpu())
    p=torch.cat(ps);return image_score(p),p

def iou(c,i,p):
    pp=restore(p,c.t['sizes'][i])>.5;gt=c.t['full_mask'][i].bool();return float((pp&gt).sum())/max(1,int((pp|gt).sum()))

def choose(y,s,floor=0.):
    best=None
    for t in torch.unique(torch.cat((s.cpu(),torch.tensor([0.,.5,1.,floor])))).tolist():
        t=max(t,floor);met=metrics(y,s,t);met['f1']=2*met['hits']/max(1,met['hits']+met['missing']+met['false_alarms'])
        if met['false_positive_rate']>.2+1e-8:continue
        key=(met['f1'],-met['false_positive_rate'],t)
        if best is None or key>best[0]:best=(key,met)
    return best[1]

def floor_value(support,center,scale):return float(((torch.quantile(support,.9)-center)/scale).sigmoid())

def summarize(pred):
    m=aggregate(pred);m['positive_iou']=float(np.mean([r['iou'] for r in pred if r['label']]));m['by_category']={cat:{**aggregate([r for r in pred if r['category']==cat]),'positive_iou':float(np.mean([r['iou'] for r in pred if r['category']==cat and r['label']]))} for cat in sorted({r['category'] for r in pred})};m['accepted_registration']=aggregate([r for r in pred if r['registration_success']]);return m

def load_model(path):
    b=torch.load(path,weights_only=True);m=make(b['arm']).cuda();m.load_state_dict(b['state']);return m,b
