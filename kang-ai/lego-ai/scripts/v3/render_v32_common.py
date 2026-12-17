"""Matched canonical-angle experiment; depends on installed V3.1 helpers."""
from __future__ import annotations
try:
    from .render_v31_common import *
except ImportError:
    from render_v31_common import *
VERSION='v3.2'
CAPS=(0,5,10,30)
FRACTIONS=(1.,.25,.5,.75)

def validate_canonical(c,plan):
    payload=dict(c);h=payload.pop('canonical_sha256')
    require(digest(payload)==h and c['status']=='PASS' and c['schema_version']==1,'Invalid canonical manifest')
    require(c['plan_sha256']==plan['plan_sha256'] and c['profile_id']==plan['profile']['profile_id'],'Canonical plan mismatch')
    contract=c['experiment_contract'];require(tuple(contract['relative_full_rotation_max_deg'])==CAPS and tuple(contract['relative_optical_axis_max_deg'])==CAPS,'Angle contract changed')
    require(all(contract[k] is True for k in ('same_stage_and_error_states_across_conditions','independent_reference_query_environment','same_normal_error_query_camera_environment','no_query_ground_truth_as_model_input')),'Experiment contract changed')
    views=c['approved_views'];by={x['stage_id']:x for x in views};require(len(views)==len(by)==c['approved_stage_count']==c['approved_view_count']==8,'Expected eight approved pilot stages')
    require(sum(len(v['target_instance_ids']) for v in views)==c['approved_target_count']==45,'Target count mismatch')
    require(c['deferred_stage_count']==len(c['deferred_views'])==1 and not set(by)&{v['stage_id'] for v in c['deferred_views']},'Invalid deferred stages')
    p={s['stage_id']:s for s in plan['stages']};require(set(p)==set(by)|{v['stage_id'] for v in c['deferred_views']},'Pilot stage mismatch')
    for uid,v in by.items():
        s=p[uid];require(all(v[k]==s[k] for k in ('product_id','assembly_id','step','source_sha256')),'Stage identity mismatch')
        require(set(v['target_instance_ids'])==set(v['covered_instance_ids']) and not v['uncovered_instance_ids'],'Unapproved visibility')
        cam=v['camera'];m=np.array(cam['camera_to_world_blender']);w=np.array(cam['world_to_camera_blender']);k=np.array(cam['intrinsic_matrix']);b=m[:3,:3]
        require(m.shape==(4,4) and np.isfinite(m).all() and np.allclose(b.T@b,np.eye(3),atol=1e-7) and np.isclose(np.linalg.det(b),1) and np.allclose(m@w,np.eye(4)) and np.allclose(FLIP@w,cam['world_to_camera_opencv']),'Invalid canonical rotation')
        require(cam['resolution']==[512,512] and np.allclose(k,[[563.2,0,255.5],[0,563.2,255.5],[0,0,1]]) and np.allclose(m[:3,3],np.array(cam['target'])+b[:,2]*cam['distance']),'Invalid canonical projection')
    return by

def expand_views(stage,count):
    base=stage['view_plans'][:count];require(len(base)==count and count in (1,2,3,4),'Expected 1-4 original views')
    out=[]
    for i,v in enumerate(base):
        for cap in CAPS:
            name=f'a{cap:02d}_v{i:04d}';uid=stage['stage_id']+'/'+name
            out.append(dict(v,view_id=uid,camera_id=uid+'/camera',reference_sample_id=uid+'/reference',normal_query_sample_id=uid+'/normal_query',condition_deg=cap,matched_view_index=i))
    return out

def matched_direction(b,rng):
    # Single tangent direction per quartet. All angles must remain physically above the table.
    for phi in rng.uniform(0,2*np.pi,128):
        z=b[:,2];t=np.cos(phi)*b[:,0]+np.sin(phi)*b[:,1];u,v,w=np.cross(z,t);A=np.array([[0,-w,v],[w,0,-u],[-v,u,0]])
        def rot(deg):
            a=np.deg2rad(deg);return (np.eye(3)+np.sin(a)*A+(1-np.cos(a))*(A@A))@b
        # Check both endpoints and intermediate path (covers all strata).
        if all(5<=np.degrees(np.arcsin(np.clip(rot(d)[2,2],-1,1)))<=85 for d in range(31)):return rot
    raise RuntimeError('No matched orbital direction within physical elevation bounds')

def build_frames_v32(corners,stage,profile,views):
    c=np.asarray(corners,float);lo=c.min(0);hi=c.max(0);center=(lo+hi)/2;radius=max(float(np.linalg.norm(hi-lo)/2),.005);floor_z=float(lo[2]-.0001)
    anchor=stage['canonical']['camera'];target=np.asarray(anchor['target']);b=np.asarray(anchor['camera_to_world_blender'])[:3,:3];n=profile['resolution'];f=n*1.1;k=np.array([[f,0,(n-1)/2],[0,f,(n-1)/2],[0,0,1.]])
    require(np.allclose(target,center,atol=1e-5),'Canonical model bounding center changed')
    out=[]
    for i in sorted({v['matched_view_index'] for v in views}):
        group=[v for v in views if v['matched_view_index']==i];require(tuple(v['condition_deg'] for v in group)==CAPS,'Incomplete matched quartet')
        v0=group[0];rng=np.random.default_rng(v0['camera_seed']);rot=matched_direction(b,rng)
        # Four strata, with the boundary first so smoke exercises the maximum angle.
        fraction=FRACTIONS[i];bases=[rot(cap*fraction) for cap in CAPS]
        dist=max(anchor['distance'],fit_distance(c,target,[b,*bases],k,n,radius))*float(rng.uniform(1.02,1.06))
        re=diverse_environment(v0['reference_environment_seed'],center,radius,floor_z,profile['samples']);qe=diverse_environment(v0['query_environment_seed'],center,radius,floor_z,profile['samples']);require(re['seed']!=qe['seed'],'Reference/query seed collision')
        for v,qb in zip(group,bases):
            cap=v['condition_deg'];q=make_camera(target,qb,dist,k,v,'query');r=make_camera(target,b,dist,k,v,'reference');angle,rotation=pose_angles(r,q)
            require(abs(angle-cap*fraction)<1e-6 and abs(rotation-cap*fraction)<1e-6,'Relative angle mismatch')
            for cam in (q,r):
                uv,z=project(c,cam);require((z>0).all() and (uv>=n*.055-1e-6).all() and (uv<=n-1-n*.055+1e-6).all(),'Framing failure')
            out.append(dict(view_id=v['view_id'],camera=q,reference_camera=r,pair_angle_deg=angle,relative_rotation_deg=rotation,angle_bin=f'0-{cap}',condition_deg=cap,matched_view_index=i,center=center.tolist(),radius=radius,reference_environment=re,query_environment=qe))
    return out

def verify_frames_v32(frames,views,stage):
    require(len(frames)==len(views),'Frame count mismatch');anchor=np.asarray(stage['canonical']['camera']['camera_to_world_blender'])[:3,:3]
    groups={}
    for f,v in zip(frames,views):
        cap=v['condition_deg'];i=v['matched_view_index'];a,r=pose_angles(f['reference_camera'],f['camera']);require(f['view_id']==v['view_id'] and f['condition_deg']==cap and f['matched_view_index']==i and abs(a-cap*FRACTIONS[i])<1e-6 and abs(r-cap*FRACTIONS[i])<1e-6,'Matched angle contract mismatch')
        ref=f['reference_camera'];q=f['camera'];require(np.allclose(np.asarray(ref['camera_to_world_blender'])[:3,:3],anchor,atol=1e-10),'Reference is not canonical')
        signature=(ref['camera_to_world_blender'],ref['intrinsic_matrix'],q['intrinsic_matrix'],q['distance'],q['target'],f['reference_environment'],f['query_environment'])
        require(ref['distance']==q['distance'] and ref['target']==q['target'] and ref['intrinsic_matrix']==q['intrinsic_matrix'],'Distance/target/K mismatch')
        if i in groups:require(signature==groups[i],'Matched nuisance variables differ')
        else:groups[i]=signature

def match_key(row):
    name=row['view_id'].rsplit('/',1)[-1];cap=int(name[1:3]);i=int(name.split('_v')[1]);state=row.get('pair_id',row.get('sample_id','')).rsplit('/',1)[-1]
    return cap, f"{row['stage_id']}/v{i:04d}/{state}"

def matched_pairs(rows):
    groups={}
    for row in rows:
        cap,key=match_key(row);g=groups.setdefault(key,{});require(cap in CAPS and cap not in g,'Duplicate condition');g[cap]=row
    require(all(set(g)==set(CAPS) for g in groups.values()),'Incomplete matched errors')
    full={key for key,g in groups.items() if all(r['four_class_eligible'] for r in g.values())}
    return full,groups
