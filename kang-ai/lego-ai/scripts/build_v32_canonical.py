#!/usr/bin/env python3
"""Step 4: seal explicitly reviewed pilot cameras; never modify geometry or render data."""
import argparse, fcntl, sys
from pathlib import Path
from build_v32_targets import ROOT, read, sha, digest, need, atomic_write
from build_v32_review import inside, validate_report, check_camera, composite

POLICY = ROOT / 'configs/v32_pilot_review_decisions.json'


def exact_file(path, directory, pattern, expected):
    if path is not None:
        need(path.is_file() and sha(path)==expected, 'File does not match reviewed snapshot: '+str(path))
        return path.resolve()
    matches = [p.resolve() for p in directory.glob(pattern) if p.is_file() and sha(p)==expected]
    need(len(matches)==1, f'Expected exactly one matching snapshot in {directory}; found {len(matches)}. Specify path explicitly.')
    return matches[0]


def verify_bundle(review_path, review):
    folder=review_path.parent; complete=read(folder/'complete.json')
    need(complete['contract']==review['contract'], 'Review contract mismatch')
    files=complete['files']
    required={'review.json','review_sheet.png'} | {r[k] for r in review['rows'] for k in ('rgb','mask')}
    need(required<=set(files), 'Missing review output hash')
    for rel,h in files.items():
        p=inside(folder,rel); need(p.is_file() and sha(p)==h,'Review output changed: '+rel)
    for r in review['rows']:
        composite(inside(folder,r['rgb']),inside(folder,r['mask']))
    return files


def prepare(t, report, review, policy, review_sha, report_sha, files):
    by=validate_report(report,t)
    need(policy['targets_sha256']==t['targets_sha256'] and policy['report_sha256']==report_sha and policy['review_sha256']==review_sha, 'Decision snapshot mismatch')
    need(review['status']=='PENDING_VISUAL_REVIEW' and review['contract']['targets_sha256']==t['targets_sha256'] and review['contract']['report_sha256']==report_sha,'Review source mismatch')
    source={(s['stage_id'],v['candidate_id']):(s,v) for s in report['stages'] for v in s['selected_views']}
    rows={(r['stage_id'],r['candidate_id']):r for r in review['rows']}
    need(len(rows)==len(review['rows'])==review['views']==len(source) and set(rows)==set(source) and review['stages']==len(by),'Review row mismatch')
    decisions=policy['decisions']; dec={(d['stage_id'],d['candidate_id']):d for d in decisions}
    need(len(dec)==len(decisions) and set(dec)==set(rows),'Every reviewed view needs exactly one decision')
    approved=[]; deferred=[]
    for key,(s,v) in source.items():
        r=rows[key]; d=dec[key]; stage=by[key[0]]
        need(r['approval']=='PENDING' and r['camera']==v['camera'] and r['status']==s['status'] and r['covered']==len(v['covered']) and r['target_count']==s['target_count'] and r['uncovered_instance_ids']==s['uncovered_instance_ids'],'Review differs from selection: '+str(key))
        check_camera(v['camera'])
        base={'stage_id':key[0],'product_id':stage['product_id'],'assembly_id':stage['assembly_id'],'step':stage['step'],'candidate_id':key[1],'camera':v['camera'],'target_instance_ids':stage['new_instance_ids'],'covered_instance_ids':v['covered'],'uncovered_instance_ids':s['uncovered_instance_ids'],'estimated_visible_pixels_512':v['estimated_visible_pixels_512'],'normal_blend':stage['normal_blend'],'current_parts':stage['current_parts'],'workspace_relative_to_runs':stage['workspace_relative_to_runs'],'source_sha256':stage['source_sha256'],'guide_rgb':{'path_relative_to_review':r['rgb'],'sha256':files[r['rgb']]},'visibility_preview':{'path_relative_to_review':r['mask'],'sha256':files[r['mask']]},'reason':d['reason']}
        if d['decision']=='APPROVE':
            need(s['status']=='PASS' and set(v['covered'])==set(stage['new_instance_ids']),'Cannot approve incomplete single-view coverage: '+str(key))
            approved.append(base)
        elif d['decision']=='DEFER':deferred.append(base)
        else:raise ValueError('Unknown decision')
    need(len(approved)==8 and len(deferred)==1 and len({v['stage_id'] for v in approved})==8,'Unexpected pilot scope')
    result={'status':'PASS','schema_version':1,'scope':'V3.2 restricted-angle pilot only; not official step mapping or measured AI performance','profile_id':t['profile_id'],'plan_sha256':t['plan_sha256'],'targets_sha256':t['targets_sha256'],'report_sha256':report_sha,'review_sha256':review_sha,'review_sheet_sha256':files['review_sheet.png'],'decision_policy_sha256':digest(policy),'approved_stage_count':len(approved),'approved_view_count':len(approved),'approved_target_count':sum(len(v['target_instance_ids']) for v in approved),'deferred_stage_count':len(deferred),'approved_views':approved,'deferred_views':deferred,'experiment_contract':{'relative_full_rotation_max_deg':[0,5,10,30],'relative_optical_axis_max_deg':[0,5,10,30],'same_stage_and_error_states_across_conditions':True,'independent_reference_query_environment':True,'same_normal_error_query_camera_environment':True,'no_query_ground_truth_as_model_input':True,'note':'Future rendering contract only. 30-degree control uses the same approved stage anchors and matched samples; do not compare against unmatched nine-stage metrics.'}}
    result['canonical_sha256']=digest(result)
    return result


def run(a):
    policy=read(POLICY); t=read(a.targets)
    report_path=exact_file(a.report, ROOT/'results/v32_canonical/view_selection','*/view_candidates_*.json',policy['report_sha256'])
    review_path=exact_file(a.review,ROOT/'results/v32_canonical/visual_review','*/review.json',policy['review_sha256'])
    report=read(report_path); review=read(review_path); files=verify_bundle(review_path,review)
    result=prepare(t,report,review,policy,sha(review_path),sha(report_path),files)
    # Source location is metadata outside the content-addressed payload; use relative root path only.
    result.pop('canonical_sha256'); result['review_directory_relative_to_project']=str(review_path.parent.relative_to(ROOT.resolve())); result['canonical_sha256']=digest(result)
    dest=a.output.resolve(); dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if dest.exists():need(read(dest)==result,'Existing canonical manifest differs; use a different output path')
        else:atomic_write(dest,result)
    print('[PASS] Approved stages:',result['approved_stage_count'],'targets:',result['approved_target_count'],'deferred:',result['deferred_stage_count'])
    print('Canonical SHA256:',result['canonical_sha256']);print('Saved:',dest)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--targets',type=Path,default=ROOT/'results/v32_canonical/pilot_v3_targets.json');p.add_argument('--report',type=Path);p.add_argument('--review',type=Path);p.add_argument('--output',type=Path,default=ROOT/'results/v32_canonical/pilot_v32_canonical.json');p.add_argument('--accept-reviewed-pilot',action='store_true',required=True,help='Explicitly accept the eight proposed views and defer Peacock 42')
    try:run(p.parse_args())
    except (OSError,ValueError,KeyError,RuntimeError) as e:print('[FAIL]',e,file=sys.stderr);return 1
    return 0
if __name__=='__main__':sys.exit(main())
