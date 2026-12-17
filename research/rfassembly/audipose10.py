"""Evaluate an unseen physical car from RGB and a stock OMR. No pose, mask, condition or filename input."""
from audiomr10 import *
from omrscore10 import *
from align09 import observe
from foreground10 import decoder10,inspect_frame
from refine09 import VisibleViews
from register09 import screen
from layercase09 import observable9,heat9,heads9,layers9,under_fields,chosen_layer,owner_scores
from audiget10 import ROWS,ROOT19,path10
def angular_observations(x,turns):
    return torch.cat([torch.rot90(x,i,(2,3))for i in range(turns)])
def restore_pixels(images,turns):
    return np.stack([np.rot90(a,-int(t),(0,1))for a,t in zip(images,turns)])
@torch.no_grad()
def pose_fit(key,obs,cover,free):
    n=len(obs);angles=4 if free else 1
    model=VisibleViews(key)
    original=angular_observations(obs,angles)
    veil=angular_observations(cover,angles)
    out=[model.fit_visible(p,q)for p,q in zip(original.split(8),veil.split(8))]
    layer,pose,score,coarse=map(torch.cat,zip(*out))
    quality=score[:,0].view(angles,n)
    # A standing support with the roof toward the sky is a weak mechanical prior only for this method.
    # Original unconstrained results are retained as the comparison.
    if free:quality=quality-.065*(pose[:,0,1].view(angles,n)<-4.).float()
    k=quality.argmax(0);take=torch.arange(n,device='cuda')+k*n
    return original[take],veil[take],pose[take],layer[take],score[take],k.cpu().numpy()
@torch.no_grad()
def compare_pose(net,head,cover_head,mobile_head,images):
    obs=observe(net,head,images)
    block=screen(cover_head,obs)
    new=obs.clone()
    new[:,0]=F.avg_pool2d(inspect_frame(net,mobile_head,np.stack(images))[:,None],2)[:,0]
    veil=screen(cover_head,new)
    def fit(x,c,free):
        _,normal=car_geometry()
        key=name_car('stock')
        with adapted(key,normal):
            return pose_fit(key,x,c,free)
    return dict(original=fit(obs,block,False),mobile=fit(new,veil,False),rotated=fit(new,veil,True))
@torch.no_grad()
def panel_for(key,net,o,c,p,l,v):
    # Keep all active candidates, including the covered ones. Do not pass geometry answers.
    o=o.half().float();c=c.half().float();l=l.half().float()
    x=observable9(net,o,l,v,c).half()
    h=heat9(heads9(),x)[:,0]
    top=layers9(key,p[:,0])
    part=under_fields(key,x,o,c,top,h)
    models,cut=chosen_layer();s=owner_scores(models,part)
    return dict(desc=part['x'].float().cpu().numpy(),valid=part['valid'].cpu().numpy(),prev=s.cpu().numpy(),
        ids=part['ids'].cpu().numpy().astype('u1'),gain=part['gain'].half().cpu().numpy(),z=h.half().cpu().numpy(),
        obs=o.half().cpu().numpy(),occ=c.half().cpu().numpy(),top=top,pose=p.cpu().numpy(),
        heat_input=x[:,[0,1,2,3,8,14,18,20,26,31,32,33,35,37,43,46,48,52,53,54,55,56,59,60,61,62,63]].half().cpu().numpy())
def shifted_camera(pose,base,variant):
    # A control with an added part at a free stud must not move the physical registration.
    from pose09 import project,rotation
    R=rotation(pose.reshape(-1,6))
    def extent(points):
        z=project(points,R,.36)[0]
        low=z.amin(1);high=z.amax(1)
        return .5*(high+low),.5*(high-low).amax(1)
    a,s=extent(base.xyz);b,t=extent(variant.xyz)
    p=pose.reshape(-1,6)
    y=p.clone();y[:,3:5]+=(b-a)/s[:,None]*p[:,5:6]
    y[:,5]*=t/s
    return y.reshape_as(pose)
@torch.no_grad()
def capture_car(net,im,fit,scenario):
    variant='stock'if scenario in ('roof','tyres')else scenario
    q,geo=car_geometry(variant);key=name_car(variant)
    o,c,p,l,v,turns=fit
    feed_images=[np.rot90(rgb,int(t),(0,1)).copy()for rgb,t in zip(im,turns)]
    if variant!='stock':
        with adapted(name_car('stock'),car_geometry()[1]):base=VisibleViews(name_car('stock'))
        with adapted(key,geo):
            other=VisibleViews(key)
            p=shifted_camera(p,base,other)
            l=other.render(p.reshape(-1,6),96,1.).reshape(len(p),2,4,96,96)
        del other,base
    data=[];control=[];prot=[]
    with adapted(key,geo):
        for i in range(0,len(im),4):
            sl=slice(i,i+4)
            panel=panel_for(key,net,o[sl],c[sl],p[sl],l[sl],v[sl])
            x,b=observe_panel(panel,feed_images[sl],q,GROUPS_CAR[scenario])
            data.append(x);control.append(b)
            prot.extend(panel['top'][:,:,:,0])
    observed={k:np.concatenate([t[k]for t in data])for k in data[0]}
    projected=restore_pixels(prot,turns)
    return observed,legacy(control),projected
def projection_probe(fit):
    o,c,p,l,v,turns=fit
    key=name_car('stock')
    with adapted(key,car_geometry()[1]):
        region=layers9(key,p[:,0])[:,:,:,0]
    return dict(ids=restore_pixels(region,turns),fg=restore_pixels((o[:,0]>.5).byte().cpu().numpy(),turns),params=p[:,0].cpu().numpy(),turns=turns)
@torch.no_grad()
def unit_test():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    build_record()
    # Technical self-check on a nominal CAD view. No held-out RGB, labels or prompt-generated photo.
    rgb=reference_frame('stock',13,31,384)[0]
    images=[rgb,np.rot90(rgb,1).copy()]
    net,head=load9();oc=load_oc();m=decoder10()
    results=compare_pose(net,head,oc,m,images)
    for mode,p in results.items():
        g=projection_probe(p);assert g['ids'].shape==(2,192,192)
        print('assembly geometry',mode,g['ids'].shape,flush=True)
    for scenario in ['roof','tyres','red_trial','round_trial']:
        a,b,z=capture_car(net,images,results['rotated'],scenario)
        assert a['ids'].shape==(2,4)and a['obs'].shape==(2,4,279)and np.isfinite(a['obs']).all()
        assert z.shape==(2,192,192)
        print('dimensions',scenario,len(a['im']),flush=True)
if __name__=='__main__':unit_test()
