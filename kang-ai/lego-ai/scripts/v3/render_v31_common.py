"""V3.1: bounded relative views, normal-only coverage, photometric diversity."""
from __future__ import annotations
import math
import numpy as np
from PIL import Image, ImageFilter
try:
    from .render_common import *
except ImportError:
    from render_common import *

VERSION = 'v3.1'
ANGLE_BINS = [(0.,0.),(2.,10.),(10.,20.),(20.,30.)]
MIN_VISIBLE = 100
MIN_MAE = 2.

def pose_angles(ref, query):
    r=np.asarray(ref['camera_to_world_blender'])[:3,:3]
    q=np.asarray(query['camera_to_world_blender'])[:3,:3]
    if np.allclose(r,q,atol=1e-12): return 0.,0.
    angle=lambda x: float(np.degrees(np.arccos(np.clip(x,-1.,1.))))
    return angle(r[:,2]@q[:,2]),angle((np.trace(r.T@q)-1.)/2.)

def make_camera(target, basis, distance, k, view, role):
    m=np.eye(4); m[:3,:3]=basis; m[:3,3]=target+basis[:,2]*distance
    w=np.linalg.inv(m); z=basis[:,2]; az=float(np.degrees(np.arctan2(z[1],z[0]))%360); el=float(np.degrees(np.arcsin(np.clip(z[2],-1,1))))
    x=np.cross([0,0,1.],z); x/=np.linalg.norm(x); y=np.cross(z,x)
    roll=float(np.degrees(np.arctan2(basis[:,0]@y,basis[:,0]@x)))
    return {'azimuth':az,'elevation':el,'roll':roll,'distance':float(distance),'location':m[:3,3].tolist(),'target':target.tolist(),'intrinsic_matrix':k.tolist(),'camera_to_world_blender':m.tolist(),'world_to_camera_blender':w.tolist(),'world_to_camera_opencv':(FLIP@w).tolist(),'camera_seed':view['camera_seed'],'camera_id':view['camera_id']+'/'+role}

def basis_for(az,el,roll):
    a,e,r=np.deg2rad([az,el,roll]);z=np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)])
    x=np.cross([0,0,1.],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    return np.column_stack([np.cos(r)*x+np.sin(r)*y,-np.sin(r)*x+np.cos(r)*y,z])

def offset_basis(basis,degrees,rng):
    if degrees==0:return basis.copy()
    # Rigid orbital rotation: full rotation and viewing-axis change both equal degrees.
    for phi in rng.uniform(0,2*np.pi,64):
        z=basis[:,2];t=np.cos(phi)*basis[:,0]+np.sin(phi)*basis[:,1];u,v,w=np.cross(z,t);A=np.array([[0,-w,v],[w,0,-u],[-v,u,0]])
        a=np.deg2rad(degrees);r=np.eye(3)+np.sin(a)*A+(1-np.cos(a))*(A@A);b=r@basis
        if 10<=np.degrees(np.arcsin(np.clip(b[2,2],-1,1)))<=75:return b
    raise RuntimeError('No valid reference orbit')

def fit_distance(corners,target,bases,k,n,radius):
    # Exact perspective constraints for positive depth and projected margins.
    margin=n*.055; center=k[0,2]; extent=min(center-margin,n-1-margin-center)
    require(extent>0,'Invalid framing')
    need=0.
    for b in bases:
        p=(corners-target)@b
        need=max(need,float(np.max(p[:,2]+np.maximum(np.abs(p[:,0])*k[0,0],np.abs(p[:,1])*k[1,1])/extent)),float(np.max(p[:,2]))+max(.0002,radius*.02))
    return max(need,.005)

def diverse_environment(seed,center,radius,floor_z,samples):
    e=environment(seed,center,radius,floor_z,samples);rng=np.random.default_rng(seed ^ 0x8A73BC)
    # Role-independent distribution. Both queries share the exact same seed and parameters.
    palette=np.array([[.12,.13,.15],[.38,.29,.20],[.52,.52,.48],[.20,.27,.30],[.65,.61,.54],[.12,.16,.11]])
    base=np.clip(palette[int(rng.integers(len(palette)))]+rng.uniform(-.045,.045,3),.02,.85)
    contrast=float(rng.uniform(.02,.20)); e['background_color']=base.tolist();e['floor_color_b']=np.clip(base*(1+contrast)+contrast*.12,0,1).tolist();e['floor_roughness']=float(rng.uniform(.45,.95))
    for i,l in enumerate(e['lights']):
        l['energy']*=float(rng.uniform(.45,1.7));l['size']=radius*float(rng.uniform(.65,2.7));l['color']=rng.uniform(.75,1,3).tolist()
    e['photometric']={'seed':int(seed ^ 0x3F9811),'exposure_ev':float(rng.uniform(-.35,.35)),'white_balance':rng.uniform(.93,1.07,3).tolist(),'noise_sigma':float(rng.uniform(0,3.0)),'blur_radius':float(rng.choice([0.,0.,.35,.65]))}
    return e

def augment_rgb(rgb,env):
    p=env['photometric'];rgb=np.asarray(rgb,dtype=np.uint8)
    # Exposure applied in approximate linear sRGB; no geometric transforms.
    x=rgb.astype(np.float32)/255.;x=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
    x=np.clip(x*(2**p['exposure_ev'])*np.asarray(p['white_balance'],dtype=np.float32),0,1)
    x=np.where(x<=.0031308,x*12.92,1.055*x**(1/2.4)-.055)
    x=np.rint(x*255).astype(np.uint8)
    if p['blur_radius']>0:x=np.asarray(Image.fromarray(x).filter(ImageFilter.GaussianBlur(p['blur_radius'])))
    rng=np.random.default_rng(p['seed']);return np.rint(np.clip(x.astype(np.float32)+rng.normal(0,p['noise_sigma'],x.shape),0,255)).astype(np.uint8)

def build_frames_v31(corners,stage,profile,views,visibility_fn=None):
    corners=np.asarray(corners,float);lo=corners.min(0);hi=corners.max(0);center=(lo+hi)/2;radius=max(float(np.linalg.norm(hi-lo)/2),.005);floor_z=float(lo[2]-.0001)
    n=profile['resolution'];focal=n*1.1;k=np.array([[focal,0,(n-1)/2],[0,focal,(n-1)/2],[0,0,1.]])
    contract=profile['camera_contract'];full=stage.get('view_plans',views);N=len(full);anchor=np.random.default_rng(full[0]['camera_seed']).uniform(0,360);seen={};out=[]
    for i,v in enumerate(views):
        rng=np.random.default_rng(v['camera_seed']);lower,upper=ANGLE_BINS[i%len(ANGLE_BINS)];degrees=float(rng.uniform(lower,upper)) if upper else 0.
        best=None
        # Candidates inside each azimuth sector. Score ONLY normal model rays, never labels.
        for j in range(3):
            az=(anchor+360*i/N+rng.uniform(-.30,.30)*360/N)%360
            el=float(rng.uniform(*contract['elevation_deg']));roll=float(rng.uniform(*contract['roll_deg']));b=basis_for(az,el,roll);rb=offset_basis(b,degrees,rng)
            dist=fit_distance(corners,center,[b,rb],k,n,radius)*float(rng.uniform(1.02,1.14))
            q=make_camera(center,b,dist,k,v,'query');r=make_camera(center,rb,dist,k,v,'reference')
            for cam in (q,r):
                uv,z=project(corners,cam);require((z>0).all() and (uv>=n*.055-1e-6).all() and (uv<=n-1-n*.055+1e-6).all(),'Framing failure')
            hits=visibility_fn(q) if visibility_fn else {};hits={int(mid):int(c) for mid,c in hits.items() if mid>0 and c>0}
            score=sum(min(c,4)**.5/(1+seen.get(mid,0))**.5 for mid,c in hits.items()) + .01*sum(hits.values())
            if best is None or score>best[0]:best=(score,q,r,hits,j)
        score,q,r,hits,j=best
        for mid,c in hits.items():seen[mid]=seen.get(mid,0)+c
        angle,rotation=pose_angles(r,q);require(angle<=30+1e-8 and rotation<=30+1e-8 and abs(angle-degrees)<1e-6,'Angle contract violated')
        out.append({'view_id':v['view_id'],'camera':q,'reference_camera':r,'pair_angle_deg':angle,'relative_rotation_deg':rotation,'angle_bin':f'{lower:g}-{upper:g}', 'center':center.tolist(),'radius':radius,'normal_view_selection':{'candidate_count':3,'chosen':j,'visible_instance_count':len(hits),'coarse_foreground_rays':sum(hits.values()),'score':float(score)},'reference_environment':diverse_environment(v['reference_environment_seed'],center,radius,floor_z,profile['samples']),'query_environment':diverse_environment(v['query_environment_seed'],center,radius,floor_z,profile['samples'])})
    return out

def quality_v31(kind,expected_pixels,actual_pixels,mae,resolution=512):
    require(kind in TYPES and min(expected_pixels,actual_pixels)>=0 and np.isfinite(mae),'Invalid quality input')
    threshold=math.ceil(MIN_VISIBLE*(resolution/512)**2)
    e=expected_pixels>=threshold;a=actual_pixels>=threshold;changed=mae>=MIN_MAE
    visibility='expected_only' if e and not a else 'actual_only' if a and not e else 'both' if e and a else 'neither'
    if not changed or not (e or a):status='review_visibility'
    elif kind=='missing' and e or kind!='missing' and e and a:status='usable_candidate'
    else:status='partial_evidence'
    return {'quality_status':status,'visibility_status':visibility,'four_class_eligible':status=='usable_candidate','binary_error_candidate':status in ('usable_candidate','partial_evidence'),'abstain_candidate':status=='review_visibility','visibility_threshold_pixels':threshold,'mae_threshold':MIN_MAE}
