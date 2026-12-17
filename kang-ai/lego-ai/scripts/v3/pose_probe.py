"""Controlled orbital perturbation, preserving camera target, K and environment."""
import copy
import math
import numpy as np

FLIP=np.diag([1.,-1.,-1.,1.])

def perturb_frame(frame, degrees, direction_deg):
    if not 0 < degrees < 90: raise ValueError('Require 0 < angle < 90')
    f=copy.deepcopy(frame); cam=f['camera']; m=np.asarray(cam['camera_to_world_blender'],dtype=float)
    target=np.asarray(cam['target'],dtype=float); offset=m[:3,3]-target
    z=offset/np.linalg.norm(offset); x=m[:3,0]; y=m[:3,1]
    phi=math.radians(direction_deg); tangent=math.cos(phi)*x+math.sin(phi)*y
    axis=np.cross(z,tangent); axis/=np.linalg.norm(axis)
    u,v,w=axis; A=np.array([[0,-w,v],[w,0,-u],[-v,u,0]])
    a=math.radians(degrees); R=np.eye(3)+math.sin(a)*A+(1-math.cos(a))*(A@A)
    m[:3,:3]=R@m[:3,:3]; m[:3,3]=target+R@offset
    inv=np.linalg.inv(m); delta=m[:3,3]-target; newz=delta/np.linalg.norm(delta)
    az=math.degrees(math.atan2(newz[1],newz[0]))%360; el=math.degrees(math.asin(float(np.clip(newz[2],-1,1))))
    x0=np.cross([0,0,1],newz)
    if np.linalg.norm(x0)>1e-10:
        x0/=np.linalg.norm(x0); y0=np.cross(newz,x0); roll=math.degrees(math.atan2(m[:3,0]@y0,m[:3,0]@x0))
    else: roll=None
    cam.update(location=m[:3,3].tolist(),distance=float(np.linalg.norm(delta)),azimuth=az,elevation=el,roll=roll,camera_to_world_blender=m.tolist(),world_to_camera_blender=inv.tolist(),world_to_camera_opencv=(FLIP@inv).tolist())
    old=f['view_id']; f['view_id']=f'{old}_offset_{degrees:g}deg'; cam['camera_id']=f['view_id']; cam['probe_offset_deg']=degrees;cam['probe_direction_deg']=direction_deg
    return f
