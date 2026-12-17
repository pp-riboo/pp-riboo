"""Neutral CAD search allowing arbitrary in-plane camera rotation and distinct rotation seeds."""
from train15 import *
from register09 import visible_fit,screen,load_oc
from refine09 import VisibleViews
from pose09 import Views,grid9,sample9,rotation,photo_box
from cadpose09 import sample_surface
from camera10 import pose_for_grading
def torch15(x):
    return torch.as_tensor(x,dtype=torch.float32,device='cuda')
class Neutral15(VisibleViews):
    def __init__(self,mesh):
        tri=mesh[0]
        # A fixed seed independent of product, metadata or chosen camera pose.
        form,_=sample_surface(.4*tri,np.full((len(tri),3),.55,'f'),np.ones(len(tri),'i'),'unpainted15')
        Views.__init__(self,'neutral15',form)
        self.rgb_weight=0.
        self.instance=None
def bank_rotation15():
    return torch15([[a,e,r]for e in range(-84,85,12)for a in range(0,360,12 if abs(e)<=60 else 24)for r in range(-180,180,20)])
class Free15(VisibleViews):
    def __init__(self,old,*,shape=True):
        self.__dict__.update(vars(old))
        self.ang=bank_rotation15()
        self.rgb_weight=0. if shape else old.rgb_weight
        # Angular coverage includes upside-down shots. No assumption about how a user holds the phone.
        self.tmask=torch.cat([self.render(x,32,1.23)[:,0].flatten(1)for x in self.ang.split(72)]).contiguous()
        self.mats=rotation(self.ang)
    def rough(self,photo,keep,box,border):
        moves=self.offsets(border)
        xy=moves[:,None,None,:2]+grid9(32)[None]*1.23*moves[:,None,None,2:]
        t=self.tmask
        base=(photo[:,:1]*keep).sum((1,2,3))[:,None]
        # Keep only the best location per camera at each iteration.
        best=None;where=None
        for j in range(0,len(moves),36):
            sl=slice(j,j+36);d=len(moves[sl])
            grid=box[:,None,None,None,:2]+box[:,None,None,None,2:]*xy[sl]
            q=sample9(torch.cat([photo[:,:1],keep],1),grid.flatten(1,2))
            q=q.view(len(box),2,d,32*32).transpose(1,2).reshape(-1,2,32*32)
            m=q[:,0]*q[:,1];vis=q[:,1]
            area=base*((32/photo.shape[-1])/(1.23*box[:,2:]*moves[None,sl,2])).square()
            hit=m@t.T;seen=vis@t.T
            dice=hit/(.54*area.reshape(-1,1)+.46*seen+.1)
            prior=1.-seen/t.sum(1)[None].clamp_min(1.)
            score=(dice-.047*prior).view(len(photo),d,-1)-.019*moves[None,sl,2:].log().abs()
            v,i=score.max(1)
            if best is None:best=v;where=i+j
            else:where=torch.where(v>best,i+j,where);best=best.maximum(v)
        # Do not spend all 7 trials on near-duplicates of a single orientation.
        ids=best.topk(128,1).indices
        ranks=best.gather(1,ids)
        rot=self.mats[ids].flatten(2)
        chosen=[]
        for t in range(7):
            first=ranks.argmax(1,keepdim=True)
            chosen.append(ids.gather(1,first))
            top=rot.gather(1,first[:,:,None].expand(-1,-1,9))
            trace=(rot*top).sum(2)
            ranks=ranks-.072*F.relu((trace-2.79)/.21)
            ranks.scatter_(1,first,-999.)
        index=torch.cat(chosen,1)
        return torch.cat([self.ang[index],moves[where.gather(1,index)]],2),best.gather(1,index)
def radio15(mask,images):
    x=torch15(np.stack(images)).permute(0,3,1,2)/255.
    assert len(mask)==len(images)
    return torch.cat([mask[:,None],F.avg_pool2d(x,4)],1)
def angle15(gt,est):
    r=matrix15(np.float64(est[:,:3]))
    dots=(gt*r).sum((1,2))
    return np.degrees(np.arccos(np.clip(.5*(dots-1.),-1.,1.)))
def masks_eval15(out,truth,camera):
    # Silhouette overlap and orientation are separate; a symmetric silhouette can match the wrong pose.
    hit=(out['map']>=.5)&truth
    merge=(out['map']>=.5)|truth
    iou=hit.sum((1,2))/merge.sum((1,2)).clip(min=1)
    angle=angle15(camera,out['pose'])
    return dict(iou=iou,angle=angle,fit=out['quality'])
def quality15(values):
    x=np.concatenate([v['iou']for v in values])
    a=np.concatenate([v['angle']for v in values])
    good=a<15
    precise=(x>=.75)&good
    return dict(n=len(x),mean_iou=float(x.mean()),median_iou=float(np.median(x)),below_50=int((x<.50).sum()),
        above_75=int((x>=.75).sum()),within_15=int(good.sum()),within_30=int((a<30).sum()),both=int(precise.sum()),
        median_deg=float(np.median(a)),utility=float(.40*x.mean()+.35*precise.mean()+.15*good.mean()+.10*(x>=.75).mean()))
def state_maps15(d,meta):
    x={}
    for k in ['previous','special','unmodified']:x[k]=predict15(k,d)
    for k in METHOD15:x[k]=predict15(asset15(k),d)
    take=meta['condition']=='photo'
    return {k:v[take]for k,v in x.items()},meta['group'][take]
def record_pose15(net,ob,mask):
    layer,pose,s,_=visible_fit(net,ob,mask)
    return dict(map=layer[:,0,0].cpu().numpy(),pose=pose[:,0].cpu().numpy(),quality=s[:,0].cpu().numpy(),backup=pose[:,1].cpu().numpy())
@torch.no_grad()
def camera_data15(net,rows,images,mesh):
    prev=Neutral15(mesh)
    q={key:radio15(r,images)for key,r in rows.items()}
    obstruction={key:screen(net,z)for key,z in q.items()}
    yield 'previous',record_pose15(prev,q['previous'],obstruction['previous'])
    keep=['image','target']
    for key in keep:yield key+'_limited',record_pose15(prev,q[key],obstruction[key])
    free=Free15(prev)
    for key in ['previous',*keep]:
        yield key+'_free',record_pose15(free,q[key],obstruction[key])
def develop_pose15():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    folder=S15/'pose_dev'
    tag=dict(source=sha09(A/'freepose15.py'),features=sha09(FEAT15/'dev.json'),training=learnset15(),
        branches={k:sha09(TRAIN15/k/'report.json')for k in METHOD15},usage='developer captures only, no per-subject adjustments')
    frozen_file(folder/'origin.json',tag)
    d,meta=join15('dev');obs,groups=state_maps15(d,meta)
    net=load_oc()
    start=perf_counter();book={};all_records=[]
    for i,n in enumerate(verified15()['development']['dev']):
        path=folder/(n+'.npz')
        if not path.is_file():
            data=load_scene15('dev',i)
            use=data['condition']=='photo'if 'condition'in data else data['kind']=='photo'
            images=data['images'][data['source'][use]]
            selected={k:v[groups==i]for k,v in obs.items()}
            response={}
            for key,o in camera_data15(net,selected,images,mesh15('dev',i)):
                response.update({key+'__'+field:v for field,v in o.items()})
            with path.open('xb')as f:np.savez(f,**response)
        # Development masks and camera are used only here to compare algorithms.
        truth=d['mask'][torch.as_tensor((meta['condition']=='photo')&(meta['group']==i),device='cuda')].cpu().numpy()>=128
        rot=np.stack([pose_for_grading(n,s)[0][:3,:3]for s in frame_names(n)])*np.float64([1,-1,-1])
        assert np.allclose(np.linalg.det(rot),1.,atol=.002)
        with np.load(path,allow_pickle=False)as rec:
            for name in sorted({k.split('__')[0]for k in rec.files}):
                rows={k.split('__')[1]:v for k,v in rec.items()if k.startswith(name+'__')}
                book.setdefault(name,[]).append(masks_eval15(rows,truth,rot))
        all_records.append(sha09(path))
        if i==0 or i%3==0:print('angle dev',i+1,n,round(perf_counter()-start,1),flush=True)
    outputs={name:quality15(v)for name,v in book.items()}
    for key,x in outputs.items():print(key,x,flush=True)
    frozen_file(folder/'scores.json',dict(plan=tag,metrics=outputs,sources=all_records))
if __name__=='__main__':develop_pose15()
