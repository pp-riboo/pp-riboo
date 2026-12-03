"""Train/dev diagnostics only. No optimizer, thresholds, or test labels changed."""
import json,importlib.util,sys
from pathlib import Path
import torch,numpy as np
import torch.nn.functional as F
sys.excepthook=lambda t,v,b:print('Diagnostic failure:',t.__name__)
root=Path(__file__).resolve().parents[2];area=Path(__file__).resolve().parent;torch.set_num_threads(2)
spec=importlib.util.spec_from_file_location('v27_diagnostic',root/'research/omr_error_v27/train.py');v27=importlib.util.module_from_spec(spec);spec.loader.exec_module(v27)
rows=json.loads((area/'records.json').read_text());ck=torch.load(root/'research/omr_error_v27/results/mixed.pt',weights_only=True)
model=v27.Net().cuda().eval();model.load_state_dict(ck['state']);generator=np.random.default_rng(2801);cosines=[];scores={}
for repeat in range(3):
    grads=[]
    for source in ['public_real_MAD','synthetic_omr']:
        selected=[]
        for label in [0,1]:
            pool=[r for r in rows if r['split']=='train' and r['source']==source and r['label']==label]
            selected += [pool[i] for i in generator.choice(len(pool),4,replace=False)]
        q,r,y,m=v27.load(selected);logit,mask=model(v27.norm(q.cuda()),v27.norm(r.cuda()));loss=F.binary_cross_entropy_with_logits(logit,y.cuda())
        grad=torch.autograd.grad(loss,model.features[0][0].weight)[0].flatten();grads.append(grad)
        scores.setdefault(source,[]).extend(logit[:4].sigmoid().detach().cpu().tolist())
    cosines.append(float(F.cosine_similarity(grads[0],grads[1],dim=0)))
sys.path.insert(0,str(area));import run
dev=[r for r in rows if r['split']=='dev' and r['source']=='public_real_MAD'];data=run.load(dev);normal=data['y']==0;accepted=torch.tensor([n['accepted'] for n in data['notes']]);same=normal&accepted
before=(data['q'].float()-data['r'].float()).abs().mean((1,2,3));after=(data['q'].float()-data['a'].float()).abs().mean((1,2,3))
syn=run.load([r for r in rows if r['split']=='train' and r['source']=='synthetic_omr']);sizes=syn['m'].flatten(1).sum(1)[syn['y']==1]
report={'scope':'train/dev only','v27_first_conv_real_vs_synthetic_classification_gradient_cosines':cosines,
        'interpretation':'Local gradient agreement/conflict on sampled training batches, not proof of the entire generalization cause',
        'v27_training_normal_scores_mean':{s:float(np.mean(v)) for s,v in scores.items()},
        'dev_normal_count':int(normal.sum()),'dev_normal_alignment_accepted':int(same.sum()),
        'dev_normal_accepted_rgb_abs_before':float(before[same].mean()) if same.any() else None,
        'dev_normal_accepted_rgb_abs_after':float(after[same].mean()) if same.any() else None,
        'synthetic_training_missing':len(sizes),'empty_masks_at80':int((sizes==0).sum()),'median_mask_pixels_at80':float(sizes.median()),
        'known_limitation':'Reference pose coverage insufficient; global 2D ECC cannot solve arbitrary 3D viewpoints'}
(area/'results/diagnostics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
