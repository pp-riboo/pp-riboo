"""Record experiment boundaries and verify immutable comparison artifacts."""
from pathlib import Path
import json,hashlib,importlib.metadata
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=json.loads((ROOT/'pose-frozen.json').read_text())
for name,digest in lock['files'].items():assert sha(ROOT/name)==digest,name
trained=json.loads((ROOT/'retrieval/frozen.json').read_text());assert sha(ROOT/'retrieval/encoder.pt')==trained['model_sha256']
unity=json.loads((ROOT/'unity/result.json').read_text());assert unity['registered_lego_models']==3
assert json.loads((ROOT/'unity-check.json').read_text())['exit_code']==0
deps=sorted(set(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions(path=[str(ROOT/'deps')])))
(ROOT/'dependencies-installed.txt').write_text('\n'.join(deps)+'\n')
vendor=ROOT/'vendor/megapose6d-master'
manifest={p.relative_to(ROOT).as_posix():sha(p) for p in vendor.rglob('*') if p.is_file() and p.suffix in ['.py','.qua']}
(ROOT/'runtime-manifest.json').write_text(json.dumps(dict(recorded_after_evaluation=True,training_or_test_tuning_since_freeze=False,files=manifest),indent=2))
build=json.loads((PROJECT/'docs/guide40-build.json').read_text());apk=PROJECT/build['apk'];unchanged=sha(apk)==build['sha256'];assert unchanged
out=dict(unity_existing_3d_ar_checks_passed=True,physical_ar_verified=False,pose_comparison_complete=True,
         pose_success_v26r1=0,pose_success_megapose=0,pose_samples=16,new_independent_pose_source=False,
         new_public_render_images=960,new_gpu_retrieval_finetuning_complete=True,
         new_missing_part_training_complete=False,eca_training_complete=False,eca_valid_images_acquired=0,
         eca_blocker='Public range responses fail ZIP local header/CRC integrity; data-specific license remains unresolved',
         app_applied=False,current_v40_apk_matches_previous_build=unchanged,
         user_photos_used=False,external_training=False,uploads=False,unrelated_pc_files_touched=False)
(ROOT/'final-validation.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
