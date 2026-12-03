from common import *

def backbone():
    b=resnet18(weights=None);b.load_state_dict(torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True,map_location='cpu'));return b.eval()

@torch.inference_mode()
def early(b,x):return b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(normalize(x))))))

@torch.inference_mode()
def features(b,q,r,color):
    aa=[q,b.layer2(q)];bb=[r,b.layer2(r)];aa.append(b.layer3(aa[-1]));bb.append(b.layer3(bb[-1]));parts=[]
    for a,z in zip(aa,bb):
        a=F.normalize(a,dim=1);z=F.normalize(z,dim=1);parts.extend([F.interpolate(1-(a*z).sum(1,keepdim=True),(96,96),mode='bilinear',align_corners=False),F.interpolate((a-z).abs().mean(1,keepdim=True),(96,96),mode='bilinear',align_corners=False)])
    parts.append((color[:,:3]-color[:,3:]).abs().mean(1,keepdim=True));a=color[:,:3].mean(1,keepdim=True);z=color[:,3:].mean(1,keepdim=True);parts.append(((a-F.avg_pool2d(a,3,1,1))-(z-F.avg_pool2d(z,3,1,1))).abs());a=F.normalize(aa[1],dim=1);z=F.normalize(bb[1],dim=1);rel=[]
    for ax,sh in [(2,1),(2,-1),(3,1),(3,-1)]:rel.append(((a*a.roll(sh,ax)).sum(1,keepdim=True)-(z*z.roll(sh,ax)).sum(1,keepdim=True)).abs())
    parts.append(F.interpolate(torch.stack(rel).mean(0),(96,96),mode='bilinear',align_corners=False));return torch.cat(parts,1)

def condition(raw,center,scale):return ((raw-center[None,:,None,None])/scale[None,:,None,None]).clamp(-3,12)

class Head(torch.nn.Module):
    def __init__(self):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Conv2d(9,32,3,padding=1),torch.nn.SiLU(),torch.nn.Conv2d(32,32,3,padding=1),torch.nn.SiLU(),torch.nn.Conv2d(32,1,1))
    def forward(self,x):return self.net(x)

def image_score(p):return p.flatten(1).topk(46,dim=1).values.mean(1)

def calibrated(score,support):
    center=torch.quantile(support,.5);scale=((torch.quantile(support,.75)-torch.quantile(support,.25))/1.349).clamp_min(.03)
    return ((score-center)/scale).sigmoid(),float(center),float(scale)

def restore(p,size):
    from geometry import crop_box
    w,h=size;l,t,r,b=crop_box(size);x1,y1,x2,y2=[round(l/w*96),round(t/h*96),round(r/w*96),round(b/h*96)];full=torch.zeros(1,96,96);full[:,y1:y2,x1:x2]=F.interpolate(p.reshape(1,1,96,96),size=(y2-y1,x2-x1),mode='bilinear',align_corners=False)[0];return full

def loss_fn(logits,target,valid,labels):
    pos=(target*valid).sum((1,2,3));neg=((1-target)*valid).sum((1,2,3));pw=(neg/pos.clamp_min(1)).clamp(1,50)[:,None,None,None];bce=F.binary_cross_entropy_with_logits(logits,target,reduction='none',pos_weight=pw);pixel=((bce*valid).sum((1,2,3))/valid.sum((1,2,3)).clamp_min(1)).mean();p=logits.sigmoid()*valid;dice=1-(2*(p*target).sum((1,2,3))+1)/((p+target*valid).sum((1,2,3))+1);positive=labels.bool();dl=dice[positive].mean() if positive.any() else logits.sum()*0;normal=(F.softplus(logits)*valid).flatten(1).topk(46,dim=1).values.mean(1);nl=normal[~positive].mean() if (~positive).any() else logits.sum()*0
    return pixel+.5*dl+.1*F.binary_cross_entropy(image_score(p).clamp(1e-5,1-1e-5),labels)+.1*nl

def gradient_mix(gr,gs,guard):
    r=torch.cat([g.flatten() for g in gr]);s=torch.cat([g.flatten() for g in gs]);dot=(r*s).sum();rn=r.norm();sn=s.norm();cos=float(dot/(rn*sn).clamp_min(1e-12));projected=False
    if guard:
        if dot<0:s=s-dot/r.square().sum().clamp_min(1e-12)*r;projected=True
        s=s*min(1.,float(rn/s.norm().clamp_min(1e-12)))
    total=r+.25*s;result=[];offset=0
    for g in gr:n=g.numel();result.append(total[offset:offset+n].reshape_as(g));offset+=n
    return result,{'cosine_before':cos,'conflict':cos<0,'projected':projected,'synthetic_to_real_norm_before':float(sn/rn.clamp_min(1e-12)),'dot_after':float((r*s).sum()),'real_norm':float(rn)}
