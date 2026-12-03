"""Broaden domain-specific research assets without changing production decisions."""
import argparse,csv,hashlib,json,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageOps
from torchvision.models import mobilenet_v3_small
from torchvision.transforms import functional as TF
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'lego_mad_v2'))
import train as legacy
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def output(name):
    p=ROOT/'results'/name;p.mkdir(parents=True,exist_ok=True)
    if (p/'metrics.json').exists():raise RuntimeError('Completed experiment preserved; use a new version for further work')
    dump(p/'protocol.json',{'seed':20261127,'task':name,'production_decision':'uncertain','can_advance':False,
        'method':'frozen ResNet18 1024-patch normal coreset, normal calibration 95th percentile' if name=='lego' else 'frozen MobileNetV3 Small, balanced linear softmax, AdamW lr .01 decay .1 fixed 200 epochs; official val used once after fitting',
        'code_sha256':sha(Path(__file__))})
    return p
def lego():
    out=output('lego');roots={}
    for parent in [ROOT.parent/'lego_mad/real',ROOT.parent/'lego_mad_v2/real',ROOT.parent/'lego_mad_v3/real',ROOT/'lego']:
        for p in parent.rglob('train'):
            if (p/'good').exists():roots[p.parent.name]=p.parent
    assert len(roots)==10,roots
    state=torch.load(ROOT.parent/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True)
    encoder=legacy.FeatureEncoder(state);fitted={};records=[];splits={};counts={}
    for cat,base in sorted(roots.items()):
        normals=sorted((base/'train/good').glob('*.jpg'),key=lambda p:int(p.stem))
        groups={'fit':normals[:-10],'calibration':normals[-10:],'test':sorted((base/'test').rglob('*.jpg'))}
        hashes={};splits[cat]={k:[str(p.relative_to(ROOT.parent)) for p in ps] for k,ps in groups.items()}
        for group,ps in groups.items():
            for p in ps:
                with Image.open(p) as im: h=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
                if h in hashes and hashes[h]!=group:raise ValueError('Cross-split duplicate '+str(p))
                hashes[h]=group
        local=[];glob=[]
        for p in groups['fit']:
            with Image.open(p) as im:a,b,_=encoder.encode(im)
            local.append(a);glob.append(b)
        fit={'patch_bank':legacy.coreset(torch.cat(local)),'global_bank':torch.cat(glob)}
        scores=[]
        for p in groups['calibration']:
            with Image.open(p) as im:scores.append(legacy.raw(encoder,fit,im,.99)[0])
        fit['threshold']=float(np.quantile(scores,.95));fitted[cat]=fit
        counts[cat]={k:len(v) for k,v in groups.items()}
        print('fitted',cat,counts[cat],flush=True)
    dump(out/'split.json',splits)
    torch.save({'backbone_state':state,'categories':fitted},out/'normal-memory.pt')
    per={}
    for cat,base in sorted(roots.items()):
        for rel in splits[cat]['test']:
            p=ROOT.parent/rel
            with Image.open(p) as im:score=legacy.raw(encoder,fitted[cat],im,.99)[0]
            records.append({'category':cat,'path':rel,'defect':p.parent.name,'label':int(p.parent.name!='good'),'distance':score,'raw_error':score>fitted[cat]['threshold']})
        rows=[r for r in records if r['category']==cat]
        per[cat]={'auroc':legacy.auroc([r['label'] for r in rows],[r['distance'] for r in rows]),
                  'errors':sum(r['label'] for r in rows),'hits':sum(r['label'] and r['raw_error'] for r in rows),
                  'normal':sum(not r['label'] for r in rows),'false_alarms':sum(not r['label'] and r['raw_error'] for r in rows)}
    dump(out/'metrics.json',{'counts':counts,'per_category':per,'rows':records,'checkpoint_sha256':sha(out/'normal-memory.pt'),
         'warning':'Scores only. Previously used categories reused for coverage, not independent improvement confirmation. No session IDs. All official defect subfolders evaluated; no defect image used in fit.'})
    print('LEGO complete',per,flush=True)
def origami():
    out=output('origami');base=ROOT/'origami';mapping=json.loads((base/'class_mapping.json').read_text())['class_to_idx']
    model=mobilenet_v3_small(weights=None).eval()
    state=torch.load(ROOT.parent/'torch-cache/checkpoints/mobilenet_v3_small-047dcff4.pth',weights_only=True)
    model.load_state_dict(state);model.requires_grad_(False)
    data={};seen=set();train_ids=set();excluded=[];inventory=[]
    for group in ['train','val']:
        rows=list(csv.DictReader((base/f'manifest_{group}.csv').open(encoding='utf-8-sig')))
        tensors=[];ys=[];paths=[]
        for i,r in enumerate(rows):
            p=base/'extracted'/r['image_path']
            with Image.open(p) as im:
                im=ImageOps.exif_transpose(im).convert('RGB');h=hashlib.sha256(im.tobytes()).hexdigest()
                if h in seen or (group=='val' and r['model_id'] in train_ids):
                    excluded.append({'path':r['image_path'],'reason':'duplicate pixels or training model_id'});continue
                seen.add(h)
                if group=='train':train_ids.add(r['model_id'])
                x=TF.normalize(TF.to_tensor(ImageOps.pad(im,(224,224))),[.485,.456,.406],[.229,.224,.225])
            with torch.inference_mode():features=model.avgpool(model.features(x.unsqueeze(0))).flatten(1)
            tensors.append(features);ys.append(mapping[r['label']]);paths.append(r['image_path'])
            inventory.append({'path':r['image_path'],'split':group,'label':r['label'],'model_id':r['model_id'],'sha256':sha(p),'pixel_sha256':h})
            if i%200==0:print('origami features',group,i,len(rows),flush=True)
        data[group]=(torch.cat(tensors),torch.tensor(ys),paths)
    dump(out/'inventory.json',{'records':inventory,'excluded':excluded})
    torch.save(data,out/'features.pt')
    x,y,_=data['train'];mean=x.mean(0);std=x.std(0).clamp_min(.05);x=(x-mean)/std
    head=torch.nn.Linear(x.shape[1],len(mapping));opt=torch.optim.AdamW(head.parameters(),lr=.01,weight_decay=.1)
    weights=1/torch.bincount(y,minlength=len(mapping)).float().clamp_min(1);weights/=weights.mean()
    for epoch in range(200):
        opt.zero_grad();loss=torch.nn.functional.cross_entropy(head(x),y,weight=weights);loss.backward();opt.step()
    vx,vy,vpaths=data['val']
    with torch.inference_mode():pred=head((vx-mean)/std).argmax(1)
    cm=torch.bincount(vy*len(mapping)+pred,minlength=len(mapping)**2).reshape(len(mapping),len(mapping))
    f1=2*cm.diag().float()/(cm.sum(0)+cm.sum(1)).clamp_min(1)
    torch.save({'backbone_state':state,'head':head.state_dict(),'mean':mean,'std':std,'classes':mapping},out/'shape-classifier.pt')
    result={'task':'21-category finished-origami shape classification; not folding correctness','train':len(y),'val':len(vy),'excluded':len(excluded),
         'accuracy':float((pred==vy).float().mean()),'macro_f1':float(f1.mean()),'confusion':cm.tolist(),
         'majority_baseline_accuracy':float((vy==torch.bincount(y).argmax()).float().mean()),
         'rows':[{'path':p,'actual':int(a),'predicted':int(b)} for p,a,b in zip(vpaths,vy,pred)],
         'checkpoint_sha256':sha(out/'shape-classifier.pt'),'source':'Zenodo 20526453 CC-BY-4.0, depositor license; image-level original provenance not independently audited',
         'limit':'No independent test, no capture session IDs, near duplicates may remain, no error labels, frozen visual encoder; classifier head learned only. Not proof of downstream assembly improvement.'}
    dump(out/'metrics.json',result);print({k:v for k,v in result.items() if k not in ['rows','confusion']},flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.manual_seed(20261127);np.random.seed(20261127)
    p=argparse.ArgumentParser();p.add_argument('task',choices=['lego','origami']);args=p.parse_args()
    globals()[args.task]()
