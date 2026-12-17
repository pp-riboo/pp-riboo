"""Deterministic V3 camera/environment planning and RGB-D checks (no Blender imports)."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

C = np.array([[1,0,0],[0,0,1],[0,-1,0]], dtype=float)
SCALE = 0.0004
FLIP = np.diag([1.,-1.,-1.,1.])
TYPES = ('missing','wrong_position','wrong_rotation')

def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8'); tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()
def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def bbox(mask):
    y,x=np.where(mask)
    return [int(x.min()),int(y.min()),int(x.max()-x.min()+1),int(y.max()-y.min()+1)] if len(x) else None

def logical_matrix(part):
    m=np.eye(4);m[:3,:3]=C@np.asarray(part['matrix']).reshape(3,3);m[:3,3]=SCALE*C@np.asarray(part['position']);return m

def project(points, camera):
    pts=np.asarray(points,dtype=float).reshape(-1,3)
    m=np.asarray(camera['world_to_camera_opencv']); k=np.asarray(camera['intrinsic_matrix'])
    xyz=pts@m[:3,:3].T+m[:3,3]; p=xyz@k.T
    return p[:,:2]/p[:,2:3],xyz[:,2]

def camera_plan(corners, view, profile):
    corners=np.asarray(corners,dtype=float); lo=corners.min(0); hi=corners.max(0)
    center=(lo+hi)/2; radius=max(float(np.linalg.norm(hi-lo)/2),.005)
    rng=np.random.default_rng(view['camera_seed']); contract=profile['camera_contract']; n=profile['resolution']
    az=float(rng.uniform(*contract['azimuth_deg'])); el=float(rng.uniform(*contract['elevation_deg'])); roll=float(rng.uniform(*contract['roll_deg']))
    a,e,r=np.deg2rad([az,el,roll]); direction=np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)])
    # Fixed intrinsics for the first pilot. Frame from the NORMAL model only.
    focal=n*1.1;k=np.array([[focal,0,(n-1)/2],[0,focal,(n-1)/2],[0,0,1.]])
    target=center+rng.uniform(-.04,.04,3)*radius
    dist=radius*float(rng.uniform(2.8,3.3)); camera=None
    for _ in range(50):
        loc=target+direction*dist
        z=(loc-target)/np.linalg.norm(loc-target); x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
        m=np.eye(4);m[:3,:3]=np.column_stack([np.cos(r)*x+np.sin(r)*y,-np.sin(r)*x+np.cos(r)*y,z]);m[:3,3]=loc
        w=np.linalg.inv(m)
        camera={'azimuth':az,'elevation':el,'roll':roll,'distance':dist,'location':loc.tolist(),'target':target.tolist(),'intrinsic_matrix':k.tolist(),'camera_to_world_blender':m.tolist(),'world_to_camera_blender':w.tolist(),'world_to_camera_opencv':(FLIP@w).tolist(),'camera_seed':view['camera_seed'],'camera_id':view['camera_id']}
        uv,depth=project(corners,camera)
        if (depth>0).all() and (uv>=n*.07).all() and (uv<=n-1-n*.07).all(): break
        dist*=1.1
    else: raise RuntimeError('Cannot frame normal geometry')
    return camera,center,radius,float(lo[2]-.0001)

def environment(seed,center,radius,floor_z,samples):
    rng=np.random.default_rng(seed); lights=[]
    bg=rng.uniform(.08,.65,3).tolist()
    for _ in range(3):
        az=rng.uniform(0,2*np.pi);el=rng.uniform(np.deg2rad(35),np.deg2rad(80))
        direction=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        lights.append({'location':(center+direction*radius*3).tolist(),'energy':float(rng.uniform(60,150)*radius**2),'color':rng.uniform(.82,1,3).tolist(),'size':radius*1.5})
    return {'seed':seed,'background_color':bg,'floor_z':floor_z,'lights':lights,'world_strength':.12,'render_samples':samples}

def build_frames(corners,stage,profile,views):
    out=[]
    for v in views:
        camera,center,radius,floor_z=camera_plan(corners,v,profile)
        out.append({'view_id':v['view_id'],'camera':camera,'center':center.tolist(),'radius':radius,
                    'reference_environment':environment(v['reference_environment_seed'],center,radius,floor_z,profile['samples']),
                    'query_environment':environment(v['query_environment_seed'],center,radius,floor_z,profile['samples'])})
    return out

def validate_arrays(rgb,seg,depth,allowed,n):
    require(rgb.shape==(n,n,3) and rgb.dtype==np.uint8,'Invalid RGB')
    require(seg.shape==(n,n) and np.isfinite(seg).all() and np.equal(seg,np.rint(seg)).all(),'Invalid segmentation')
    require(set(np.unique(seg)).issubset(set(allowed)|{0}),'Unknown mask ID')
    require(depth.shape==(n,n),'Invalid depth shape')
    fg=seg>0
    require(fg.any(),'Empty LEGO mask')
    require(np.isfinite(depth[fg]).all() and (depth[fg]>0).all(),'Invalid foreground depth')
    return fg
