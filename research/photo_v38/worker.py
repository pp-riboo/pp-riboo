"""Local GPU pose candidate from frozen v26r1; new v38 CNN is not silently substituted."""
import os,sys,json,argparse,time
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
from registry import PROJECT,export
AREA=Path(__file__).resolve().parent
def run(image,key):
    sys.path.insert(0,str(PROJECT/'research/alignment_v26r1'))
    from recovery_r1 import Recovery,decide24,setup,read,sha,V26,ROOT
    from geometry26 import normalized_mesh
    import render20,numpy as np
    from PIL import Image
    setup();mesh,digest=export(key,AREA/'cache/models');folder=AREA/'cache/templates'/digest;index=folder/'index.json'
    lock=read(ROOT/'results/frozen.json');parent=read(V26/'results/frozen.json');assert sha(V26/'results/frozen.json')==lock['parent_frozen_sha256']
    for n,h in lock['sources'].items():assert sha(ROOT/n)==h
    for group,base in [('models',V26/'results'),('sources',V26),('artifacts',V26/'results'),('dependencies',PROJECT/'research')]:
        for n,h in parent[group].items():assert sha(base/n)==h
    if not index.exists():
        old=render20.ROOT
        try:render20.ROOT=AREA;records=render20.templates(render20.read_mesh(mesh),folder)
        finally:render20.ROOT=old
        index.write_text(json.dumps(records))
    refs=[{**t,'path':str(AREA/t['path'])} for t in read(index)]
    pipeline=Recovery();raw=pipeline.predict(image,key,mesh,refs);chosen=decide24(raw,lock['policy']);m=normalized_mesh(mesh)
    with Image.open(image) as im:w,h=im.size
    fit=chosen['registration'];result=dict(schema_version=1,model_key=key,asset_sha256=digest,width=w,height=h,
        source='v26r1_photo_cad_pose',status='manual_required',can_advance=False,physical_ar_verified=False,
        center=m['center'].tolist(),diameter=float(m['diameter']),rotation=[],translation=[],intrinsic=[],
        reason='정렬을 확정하지 못했어요. 다른 각도로 찍거나 위치를 직접 맞춰 주세요.',candidates=len(raw['candidates']))
    if fit.get('accepted'):
        K=np.linalg.inv(np.array(chosen['crop_matrix']))@np.array(chosen['approximate_intrinsic_crop'])
        result.update(status='candidate',rotation=np.array(fit['rotation_world_to_camera']).flatten().tolist(),translation=fit['translation'],intrinsic=K.flatten().tolist(),
            reason='AI 정렬 후보예요. 실제 부품 위치와 맞는지 확인해 주세요.',support_score=float(fit['support_score']))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True);p.add_argument('--model-key',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();start=time.monotonic()
    result=run(a.image,a.model_key);result['seconds']=round(time.monotonic()-start,2);a.output.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({k:result[k] for k in ['model_key','status','candidates','seconds']}))
