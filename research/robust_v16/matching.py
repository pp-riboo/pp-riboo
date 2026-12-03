"""Label-independent normal-reference reranking and bounded local correspondence."""
from common import *
from geometry import cv2,warp,descriptor,align
from network import early

def object_mask(a):
    hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV);center=np.zeros((384,384),np.uint8);cv2.ellipse(center,(192,192),(177,177),0,0,360,1,-1)
    mask=(((hsv[:,:,1]>80)|((a.min(2)>160)&(hsv[:,:,1]<65)))& (center>0)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8));mask=cv2.dilate(mask,np.ones((9,9),np.uint8))
    return mask if mask.sum()>1000 else center

def tensor(a):return torch.from_numpy(a.copy()).permute(2,0,1)[None].float().cuda()

@torch.inference_mode()
def adjusted(q,r,color,valid):
    qn=F.normalize(q.float(),dim=1);rn=F.normalize(r.float(),dim=1);costs=[];shifted=[];vvs=[];cc=[]
    for dy in [-2,0,2]:
        for dx in [-2,0,2]:
            v=valid.roll((dy,dx),(2,3)).clone()
            if dy>0:v[:,:,:dy]=0
            elif dy<0:v[:,:,dy:]=0
            if dx>0:v[:,:,:,:dx]=0
            elif dx<0:v[:,:,:,dx:]=0
            rr=r.roll((dy,dx),(2,3));cost=1-(qn*rn.roll((dy,dx),(2,3))).sum(1,keepdim=True);cost=F.avg_pool2d(cost,5,1,2)+10*(1-v)
            costs.append(cost);shifted.append(rr);vvs.append(v);cc.append(color.roll((dy,dx),(2,3)))
    costs=torch.cat(costs,1);choice=costs.argmin(1,keepdim=True);out=torch.zeros_like(r);vo=torch.zeros_like(valid);co=torch.zeros_like(color)
    for j,(rr,v,c) in enumerate(zip(shifted,vvs,cc)):
        m=(choice==j);out+=rr*m;vo+=v*m;co+=c*m
    return out,co,vo,costs.min(1,keepdim=True).values

@torch.inference_mode()
def choose(b,q,a,candidates):
    # candidates: (path, raw reference RGB, SIFT transform), no labels/masks accepted here.
    qm=object_mask(a);best=None
    for path,ref,registration in candidates:
        if not registration['success']:continue
        warped,v=warp(ref,registration);r=early(b,tensor(warped));valid=F.interpolate(torch.from_numpy(v.copy()).float()[None,None].cuda(),(96,96),mode='nearest');color=F.interpolate(tensor(warped)/255,(96,96),mode='bilinear',align_corners=False)
        r,color,valid,cost=adjusted(q,r,color,valid)
        fg=(qm|object_mask(warped)).astype(np.float32);mask=F.interpolate(torch.from_numpy(fg)[None,None].cuda(),(96,96),mode='nearest')*valid;values=cost[mask>.5]
        if len(values)<20:continue
        score=float(values.sort().values[:max(1,int(len(values)*.7))].mean())
        if best is None or score<best[0]:best=(score,path,r.half().cpu(),color.half().cpu(),valid.cpu(),registration)
    return best
