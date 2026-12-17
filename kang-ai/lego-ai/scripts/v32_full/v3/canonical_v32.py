"""Normal-only canonical camera candidate ranking; no Blender dependency."""
import math
import numpy as np


def basis_for(az, el):
    a,e=np.deg2rad([az,el]); z=np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)])
    x=np.cross([0.,0.,1.],z); x/=np.linalg.norm(x); y=np.cross(z,x)
    return np.column_stack([x,y,z])


def camera(corners, az, el, n=512):
    c=np.asarray(corners,dtype=float); lo=c.min(0); hi=c.max(0); center=(lo+hi)/2
    b=basis_for(az,el); p=(c-center)@b; f=n*1.1; h=(n-1)/2; extent=h-n*.055
    distance=max(.005,float(np.max(p[:,2]+np.maximum(abs(p[:,0]),abs(p[:,1]))*f/extent)),float(p[:,2].max())+.0002)*1.04
    m=np.eye(4);m[:3,:3]=b;m[:3,3]=center+b[:,2]*distance
    w=np.linalg.inv(m);k=np.array([[f,0,h],[0,f,h],[0,0,1.]])
    return dict(azimuth=float(az),elevation=float(el),roll=0.,distance=distance,location=m[:3,3].tolist(),target=center.tolist(),intrinsic_matrix=k.tolist(),camera_to_world_blender=m.tolist(),world_to_camera_blender=w.tolist(),world_to_camera_opencv=(np.diag([1,-1,-1,1])@w).tolist(),resolution=[n,n])


def metrics(counts, targets, n, threshold=100):
    # Estimated visible projected area at 512 px, not a physical surface fraction.
    pixels={u:float(counts.get(u,0))*(512/n)**2 for u in targets}
    covered=[u for u in targets if pixels[u]>=threshold]
    cov=len(covered)/len(targets)
    size=sum(min(v/(threshold*4),1.) for v in pixels.values())/len(targets)
    occupancy=sum(counts.values())/(n*n)
    score=.65*cov+.25*size+.10*min(occupancy/.08,1.)
    return dict(estimated_visible_pixels_512=pixels,covered=covered,coverage=cov,foreground_fraction=occupancy,score=score)


def shortlist(rows, targets, top=6):
    ranked=sorted(rows,key=lambda r:(-r['score'],r['candidate_id']))
    chosen={r['candidate_id']:r for r in ranked[:top]}
    for u in targets:
        r=min(rows,key=lambda r:(-r['estimated_visible_pixels_512'][u],-r['score'],r['candidate_id']))
        chosen[r['candidate_id']]=r
    return list(chosen.values())


def select_views(rows, targets, limit=3):
    if not rows or not targets:raise ValueError('Empty rows or targets')
    remaining=set(targets); selected=[]; pool=list(rows)
    while pool and len(selected)<limit:
        r=min(pool,key=lambda r:(-len(remaining.intersection(r['covered'])),-r['score'],r['candidate_id']))
        new=remaining.intersection(r['covered'])
        if selected and not new:break
        selected.append(r);remaining-=new;pool.remove(r)
        if not remaining:break
    return selected,sorted(remaining)
