"""Independent CPU-only orientation/coordinate review; no training or edits to inputs."""
from pathlib import Path
import hashlib,io,json,sys,importlib.util
import numpy as np
from PIL import Image
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parent;EVAL=RESEARCH/'target_v50_oriented_eval'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('orientation_under_review',EVAL/'preprocess.py');loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)

def blob(code):
    a=np.repeat(np.arange(6,dtype=np.uint8).reshape(2,3)[:,:,None],3,2);out=io.BytesIO();im=Image.fromarray(a)
    if code is None:im.save(out,format='PNG')
    else:
        e=Image.Exif();e[274]=code;im.save(out,format='PNG',exif=e)
    return out.getvalue()

checks={};expected={1:[[0,1,2],[3,4,5]],2:[[2,1,0],[5,4,3]],3:[[5,4,3],[2,1,0]],4:[[3,4,5],[0,1,2]],5:[[0,3],[1,4],[2,5]],6:[[3,0],[4,1],[5,2]],7:[[5,2],[4,1],[3,0]],8:[[2,5],[1,4],[0,3]]}
for code in range(1,9):
    rgb,meta=loader.canonical_rgb(blob(code));checks['EXIF'+str(code)]=np.array_equal(rgb[:,:,0],expected[code]) and meta['exif_orientation']==code
rgb,meta=loader.canonical_rgb(blob(None));checks['no_tag_identity']=np.array_equal(rgb[:,:,0],expected[1]) and meta['exif_orientation'] is None
cal=dict(intrinsics_mtx=[[20.,0.,1.],[0.,21.,1.],[0.,0.,1.]],dist_coeffs=[0.,0.,0.,0.,0.]);before=json.dumps(cal)
for code in [1,6,8]:
    rgb,k,meta=loader.decode(blob(code),cal,long_edge=7);w,h=meta['canonical_dimensions_wh'];rw,rh=meta['processed_dimensions_wh'];wanted=np.diag([rw/w,rh/h,1.])@np.asarray(cal['intrinsics_mtx']);checks['declared_resize_K_'+str(code)]=bool(np.array_equal(k,wanted))
checks['caller_calibration_unmodified']=json.dumps(cal)==before
cal1=read(RESEARCH/'resources_v42/sources/model1-calibration.json');K=np.asarray(cal1['intrinsics_mtx']);height=2848
H=np.array([[0.,-1.,height-1],[1.,0.,0.],[0.,0.,1.]]);Q=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
K_rotated=H@K@Q.T;rng=np.random.default_rng(51);xyz=rng.normal(size=(100,3));xyz[:,2]=np.abs(xyz[:,2])+3
pixel=xyz@K.T;pixel/=pixel[:,2:];rotated=xyz@Q.T@K_rotated.T;rotated/=rotated[:,2:]
checks['raw_camera_rotation_identity']=bool(np.allclose(rotated,pixel@H.T,atol=1e-9))
checks['unchanged_K_is_not_raw_camera_rotation']=not np.array_equal(K,K_rotated)
protocol=None
if (EVAL/'protocol-frozen.json').is_file():
    protocol=read(EVAL/'protocol.json');lock=read(EVAL/'protocol-frozen.json');checks['protocol_freeze']=sha(EVAL/'protocol.json')==lock['protocol_sha256']
    for n,d in protocol['source_hashes'].items():checks['source:'+n]=sha(EVAL/n)==d
    for n,d in protocol['immutable_inputs'].items():checks['preserved:'+n]=sha(RESEARCH/n)==d
    checks['112_fixed_cases']=len(protocol['cases'])==112
    checks['posthoc_not_independent']=not protocol['independent_or_blind_validation'] and protocol['previous_answers_already_known']
    checks['coordinate_assumption_declared']=protocol['provider_K_GT_display_convention_verified'] is False and protocol['physical_camera_correction_claimed'] is False
    checks['same_v49_policy']=protocol['gates']['v49']==read(RESEARCH/'proposals_v49_native/frozen.json')['policy']
    checks['same_v50_policy']=protocol['gates']['v50']==read(RESEARCH/'target_v50_calibrated/frozen.json')['policy']
    checks['public_source_paths_inside_dataset']=all(r['source'].startswith('dataset/') and '..' not in Path(r['source']).parts for r in protocol['cases'])
acquisition=None
if (EVAL/'source-revision.json').is_file():
    revision=read(EVAL/'source-revision.json')
    checks['revision_original_source']=sha(EVAL/revision['original_script'])==revision['original_script_sha256']
    checks['revision_executed_source']=sha(EVAL/revision['executed_script'])==revision['executed_script_sha256']
    checks['revision_protocol']=sha(EVAL/'protocol.json')==revision['protocol_sha256']
    checks['revision_no_model_or_rule_change']=not revision['preprocess_rule_changed'] and not revision['model_policy_changed']
if (EVAL/'acquisition.json').is_file():
    a=read(EVAL/'acquisition.json');acquisition={k:a[k] for k in ['orientation_counts','metadata_orientation_unchanged_count','processed_pixels_unchanged_count','provider_K_GT_display_convention_verified']}
    checks['orientation1_pixel_K_reproduced']=all(r['processed_pixels_unchanged'] and r['intrinsic_unchanged'] for r in a['rows'] if r['exif_orientation'] in [None,1])
summary=None
if (EVAL/'inference-summary.json').is_file():summary=read(EVAL/'inference-summary.json')
prediction_audit=None
if (EVAL/'predictions-frozen.json').is_file():
    lock=read(EVAL/'predictions-frozen.json')
    for n,d in lock['files'].items():checks['prediction_freeze:'+n]=sha(EVAL/n)==d
    old={r['id']:r for r in read(RESEARCH/'target_v50_eval/predictions.json')['rows']}
    predicted=read(EVAL/'predictions.json')['rows'];counts=dict(unchanged=0,changed=0,changed_with_old_pose_reuse=0)
    checks['predicted_same_112_ids']=len(predicted)==112 and {r['id'] for r in predicted}==set(old)
    for row in predicted:
        before=old[row['id']];same=row['processed_pixels_unchanged'] and row['intrinsic_unchanged'];counts['unchanged' if same else 'changed']+=1
        checks['same_model:'+row['id']]=row['model']==before['model']
        for method in ['v47','v49','v50']:
            origin=row[method+'_pose_origin'] or ''
            if not same and origin.startswith('prior_'):counts['changed_with_old_pose_reuse']+=1
            if same:
                checks['same_scores:'+row['id']+':'+method]=bool(np.allclose(row[method+'_scores'],before[method+'_scores'],rtol=0,atol=1e-4))
                checks['same_index:'+row['id']+':'+method]=row[method+'_index']==before[method+'_index']
                a,b=row[method+'_pose'],before[method+'_pose']
                checks['same_pose:'+row['id']+':'+method]=(a is None and b is None) or (a is not None and b is not None and bool(np.allclose(a,b,rtol=0,atol=1e-6)))
    checks['no_old_pose_for_changed_input']=counts['changed_with_old_pose_reuse']==0
    prediction_audit=counts
report=dict(checks=checks,all_passed=all(checks.values()),protocol_available=protocol is not None,acquisition=acquisition,inference_summary=summary,
  prediction_audit=prediction_audit,
  source_review=dict(decode_uses_only_EXIF_not_GT=True,orientation_before_undistort=True,provider_K_D_kept=True,per_axis_K_resize=True),
  model1_coordinate_example=dict(raw_dimensions_wh=[4272,2848],EXIF6_display_dimensions_wh=[2848,4272],provider_K=K.tolist(),physical_K_if_raw_camera_convention=K_rotated.tolist()),
  caveat='provider K/GT frame not documented; this is posthoc sensitivity under an explicit display-frame assumption, not confirmed camera correction or independent validation',
  official_README_reviewed='https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/main/README.md',
  official_README_has_EXIF_K_frame_specification=False,model_or_policy_changed=False,GPU_used=False,test_pose_answers_opened_by_this_audit=False)
(HERE/'orientation-review.json').write_text(json.dumps(report,indent=2),encoding='utf-8');assert all(checks.values())
print(json.dumps(dict(checks=len(checks),all_passed=True,protocol_available=protocol is not None,acquisition_available=acquisition is not None)))
