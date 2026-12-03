"""Freeze the metadata-defined display rule before rereading any raw JPEG."""
from pathlib import Path
import hashlib
import json
from PIL import Image

HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parent
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert not (HERE/'protocol-frozen.json').exists()
    previous=RESEARCH/'target_v50_eval';old=read(previous/'predictions.json')['rows']
    tree=read(RESEARCH/'external_v18/source/PIXIE-dataset-tree.json');index={r['path']:r for r in tree['tree']}
    selected=read(RESEARCH/'target_v50/selected.json');candidate=selected['selected']
    assert candidate=='target_v50_calibrated' and selected['selected_before_test']
    cases=[]
    for row in old:
        source=row['source'].removeprefix('public/pixie/');item=index[source]
        cases.append(dict(id=row['id'],model=row['model'],scope=row['scope'],source=source,
            original_size=item['size'],original_blob_sha=item['sha'],previous_image=row['image'],
            previous_image_sha256=row['image_sha256'],previous_intrinsic=row['intrinsic'],
            previous_dimensions_wh=list(Image.open(RESEARCH/row['image']).size),
            center=row['center'],diameter=row['diameter']))
    assert len(cases)==112 and len({r['id'] for r in cases})==112
    total=sum(r['original_size'] for r in cases);assert total<=450_000_000
    inputs=['target_v50_eval/predictions-frozen.json','target_v50_eval/predictions.json',
        'target_v50/selected.json',candidate+'/frozen.json','proposals_v49_native/frozen.json',
        'external_v18/source/PIXIE-dataset-tree.json','resources_v42/pose-frozen.json',
        'resources_v42/runtime-manifest.json']
    inputs += [f'resources_v42/sources/model{i}-calibration.json' for i in range(1,5)]
    sources=['freeze.py','preprocess.py','test_preprocess.py','acquire.py','compare.py','evaluate.py','verify.py']
    protocol=dict(kind='posthoc_display_orientation_provider_K_sensitivity',date='2026-12-02',
        independent_or_blind_validation=False,previous_answers_already_known=True,
        description='same112 fixed model/gates; standardized EXIF display decode; no transform or gate chosen from GT',
        decode_order=['PIL ImageOps.exif_transpose using source orientation only','RGB conversion',
            'cv2.undistort with unchanged provider K/D',
            'preserve each prior640-size; swap output dimensions only for EXIF5/6/7/8; per-axis K scaling'],
        provider_K_GT_display_convention_verified=False,physical_camera_correction_claimed=False,
        principal_point_caveat='provider K principal point resembles raw landscape dimensions; keeping K on display pixels is an explicit unverified convention assumption',
        no_extra_GT_or_camera_axis_transform=True,metadata_recorded=['Orientation','dimensions'],
        immutable_inputs={n:sha(RESEARCH/n) for n in inputs},source_hashes={n:sha(HERE/n) for n in sources},
        candidate=candidate,model_freeze_path=candidate+'/frozen.json',
        gates=dict(v47=.5030017197132111,v49=read(RESEARCH/'proposals_v49_native/frozen.json')['policy'],
                   v50=read(RESEARCH/candidate/'frozen.json')['policy']),
        original_commit=tree['sha'],cases=cases,case_count=112,original_total_bytes=total,
        network_budget_reserved_cap_bytes=450_000_000,raw_files_persisted=False,
        model_training=False,policy_selection=False,old_primary_overwritten=False,app_applied=False,
        cache_rule='old pose only if decoded pixel SHA, K, CAD/model and box match; otherwise recompute',
        score_phase='reread GT only after new predictions freeze; known answers do not become unseen again')
    with (HERE/'protocol.json').open('x',encoding='utf-8') as stream:json.dump(protocol,stream,indent=2)
    with (HERE/'protocol-frozen.json').open('x',encoding='utf-8') as stream:json.dump(dict(
        protocol_sha256=sha(HERE/'protocol.json'),raw_reread_started=False,
        rule_set_before_raw_reread=True,posthoc_not_independent=True),stream,indent=2)
    print(json.dumps(dict(cases=112,original_total_bytes=total,network_cap_bytes=450_000_000,
                         protocol_frozen=True,raw_read=False)))


if __name__=='__main__':main()
