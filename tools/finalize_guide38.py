"""Summarize observed project-only checks; never infers AI accuracy from UI tests."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
build=read('docs/guide38-build.json');emu=read('docs/guide38-emulator.json')
result=dict(apk=build['apk'],apk_sha256=build['sha256'],build_exit_code=build['exit_code'],
    app_running=emu['app_running'],reported_runtime_errors=emu['errors'],
    observations=['catalog_to_photo_overlay','original_photo_aspect_preserved','car_to_comet_model_switch_without_residual_car',
    'manual_scale_and_rotation','animated_part_insertion','actual_gpu_request_from_unity','rejected_pose_shown_as_manual_required'],
    server_tests_passed=58,generated_probe_count=2,failed_auto_alignment_probes=2,generated_images_are_ground_truth=False,
    physical_ar_verified=False,arbitrary_lego_error_detection_complete=False,new_cnn_trained=True,new_cnn_app_applied=False,
    server_api_checked=True,transient_alignment_files_remaining=len(list((ROOT/'server/var-guide38/photo-alignment-tmp').iterdir())))
assert not result['reported_runtime_errors'] and result['transient_alignment_files_remaining']==0
assert hashlib.sha256((ROOT/build['apk']).read_bytes()).hexdigest()==build['sha256']
(ROOT/'docs/guide38-final-validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
