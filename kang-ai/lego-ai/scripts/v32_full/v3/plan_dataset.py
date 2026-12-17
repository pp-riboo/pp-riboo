"""Create deterministic stage/view plans, not actual render jobs or error labels."""
from __future__ import annotations
import hashlib
import json
from .config import stable_seed


def select_steps(n, mode):
    if n < 1:
        return []
    if mode == 'all':
        return list(range(1,n+1))
    if mode == 'early_middle_late':
        return sorted({max(1,(n+3)//4), (n+1)//2, n})
    raise ValueError(f'Unknown selection mode {mode}')


def build_plan(targets, profile):
    jobs=[]
    pilot=set(profile['pilot_targets'])
    eligible={t['uid'] for t in targets if t['status']=='enabled'}
    if pilot-eligible:
        raise ValueError(f'Unknown or unavailable pilot targets: {sorted(pilot-eligible)}')
    for t in targets:
        if t['status']!='enabled' or (pilot and t['uid'] not in pilot):
            continue
        for step in select_steps(t['top_level_stages'],profile['stage_selection']):
            stage_id=f"{t['uid']}/step_{step:03d}"
            seeds=(profile['seed'],t['source_sha256'],stage_id)
            views=[]
            for i in range(profile['views_per_stage']):
                view=f'{stage_id}/view_{i:04d}'
                # Normal/error query share a planned camera and environment;
                # reference has same planned camera, independent environment.
                views.append({'view_id':view,'camera_id':f'{view}/camera',
                              'camera_seed':stable_seed(*seeds,i,'camera'),
                              'reference_environment_seed':stable_seed(*seeds,i,'reference_environment'),
                              'query_environment_seed':stable_seed(*seeds,i,'query_environment'),
                              'reference_sample_id':f'{view}/reference',
                              'normal_query_sample_id':f'{view}/normal_query'})
            jobs.append({'stage_id':stage_id,'product_id':t['product_id'],'assembly_id':t['assembly_id'],
                         'source_file':t['source_file'],'source_sha256':t['source_sha256'],'target':t['target'],
                         'step':step,'expected_part_references':sum(t['parts_added_by_stage'][:step]),
                         'error_budget':profile['error_budget'],'geometry_seed':stable_seed(*seeds,'geometry'),
                         'view_plans':views})
    # One reference and normal query per stage/view, reused by all accepted error states.
    n=len(jobs);v=profile['views_per_stage'];e=sum(profile['error_budget'].values())
    max_errors=n*e; images=n*v*(2+e)
    plan={'schema_version':1,'status':'PLAN_ONLY','profile':profile,
          'summary':{'selected_assemblies':len({j['stage_id'].rsplit('/',1)[0] for j in jobs}),
                     'selected_stages':n,'max_error_states':max_errors,'reference_images':n*v,
                     'normal_query_images':n*v,'max_error_query_images':max_errors*v,
                     'max_unique_rgb_images':images,'max_depth_gib_uncompressed':images*profile['resolution']**2*4/1024**3},
          'notes':['Error counts are upper bounds, not generated candidates.',
                   'Actual K/extrinsics/environment and visibility checks require geometry and renderer.',
                   'Stage numbers describe nonempty Type-1 MPD steps, not verified official manual steps.',
                   'Product split intentionally not assigned until valid error coverage is measured.'],
          'stages':jobs}
    plan['plan_sha256']=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return plan
