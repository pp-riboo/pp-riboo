"""Build an offline inference bundle from reviewed tensor weights, never photos."""
import ast, hashlib, json, shutil, zipfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'dist/truck-real-v60'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'research/generalization_v10'
    vendor=source/'vendor'
    paths=[vendor/'dinov2/__init__.py']
    for sub in ('layers','models','hub'):
        paths+=list((vendor/'dinov2'/sub).glob('*.py'))
    for p in paths:
        target=OUT/'vendor'/p.relative_to(vendor);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    shutil.copyfile(vendor/'LICENSE',OUT/'LICENSE-DINOv2.txt')
    shutil.copyfile(vendor/'MODEL_CARD.md',OUT/'MODEL_CARD-DINOv2.md')
    weight=source/'weights/dinov2_vits14_reg4_pretrain.pth'
    assert sha(weight)==json.loads((source/'acquisition.json').read_text())['weights_sha256']
    # Rewrite as a plain tensor-only checkpoint; no source checkpoint metadata survives.
    base=torch.load(weight,map_location='cpu',weights_only=True)
    assert all(isinstance(v,torch.Tensor) and torch.isfinite(v).all() for v in base.values())
    torch.save(dict(base),OUT/'backbone.pt')
    heads={}
    for kind in ('frozen','lora'):
        for seed in (6001,6002):
            name=f'{kind}-{seed}'
            state=torch.load(HERE/'private'/(name+'.pt'),map_location='cpu',weights_only=True)
            keys=['head.weight','head.bias']+(['block.attn.qkv.down.weight','block.attn.qkv.up.weight'] if kind=='lora' else [])
            heads[name]={k:state[k].detach().clone() for k in keys}
            assert all(torch.isfinite(v).all() for v in heads[name].values())
    torch.save(heads,OUT/'heads.pt')
    tree=ast.parse((HERE.parent/'truck_real_v59/intake.py').read_text())
    crop=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='object_crop')
    (OUT/'crop.py').write_text('"""Metadata-free crop for this desk-capture pilot; not a general detector."""\nimport cv2\nimport numpy as np\nfrom PIL import Image, ImageOps\n\n'+ast.unparse(crop)+'\n',encoding='utf-8')
    config=dict(model_version='truck-real-v60',status='experimental_not_approved',model_key='truck31146-real-review',
                backbone='DINOv2 ViT-S/14 registers',source_commit='7764ea0f912e53c92e82eb78a2a1631e92725fc8',
                upstream_weight_sha256=sha(weight),backbone_sha256=sha(OUT/'backbone.pt'),heads_sha256=sha(OUT/'heads.pt'),
                ensemble=['lora-6001','lora-6002'],threshold_for_research_only=json.loads((HERE/'private/lora-policy.json').read_text())['threshold'],
                input_side=168,labels={'0':'user-labelled normal','1':'user-labelled assembly error'},automatic_approval=False,
                part_identification=False,normal_manual_steps_unknown=True)
    (OUT/'model.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    evaluation=json.loads((HERE/'private/evaluation.json').read_text())['summary']
    (OUT/'evaluation.json').write_text(json.dumps({'scope':'same-build internal holdout; reused error test; no independent session','results':evaluation},indent=2),encoding='utf-8')
    (OUT/'requirements.txt').write_text('torch>=2.6,<2.7\nnumpy>=2,<3\nPillow>=11\nopencv-python-headless>=4.10,<5\n',encoding='utf-8')
    print({'bundle_directory':'dist/truck-real-v60','models':list(heads),'training_images_included':False})

if __name__=='__main__':main()
