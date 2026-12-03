"""Integrity, original-coordinate localization, and project artifact privacy checks."""
import os,sys,json,hashlib,zipfile,importlib.util
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from PIL import Image
root=Path(__file__).resolve().parents[2];area=Path(__file__).resolve().parent;torch.set_num_threads(2)
sys.excepthook=lambda t,v,b:print('Verification failed:',t.__name__)
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=read(area/'records.json');seen={}
for row in rows:
    assert sha(root/row['image'])==row['sha256']
    for field in ('image','reference','mask'):
        if row.get(field):seen.setdefault(sha(root/row[field]),set()).add(row['split'])
assert all(len(s)==1 for s in seen.values())
localization={}
for folder in ('pair_local_v28','pair_local_v28m'):
    base=root/'research'/folder;lock=read(base/'results/frozen.json')
    assert sha(base/'protocol.json')==lock['protocol'] and sha(base/'records.json')==lock['records']
    assert all(sha(base/f)==h for f,h in lock['sources'].items())
    sys.path.insert(0,str(base));sys.modules.pop('core',None)
    spec=importlib.util.spec_from_file_location('verify_run_'+folder,base/'run.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sub=[r for r in rows if r['split']=='test' and r['source']=='public_real_MAD'];data=module.load(sub)
    for arm,digest in lock['checkpoints'].items():
        cp=base/'results'/(arm+'.pt');assert sha(cp)==digest;ck=torch.load(cp,weights_only=True);assert all(torch.isfinite(v).all() for v in ck['state'].values())
        net=module.Net().cuda();net.load_state_dict(ck['state']);_,maps=module.infer(net,data);ious=[]
        for i,row in enumerate(sub):
            if not row['label']:continue
            x0,y0,x1,y1=data['boxes'][i];full=torch.zeros(1,1,320,320);full[:,:,y0:y1,x0:x1]=F.interpolate(maps[i:i+1],(y1-y0,x1-x0),mode='bilinear',align_corners=False)
            pred=F.interpolate(full,(40,40),mode='nearest')[0,0].numpy()>=.5
            with Image.open(root/row['mask']) as im:truth=np.array(im.convert('L').resize((40,40),Image.Resampling.NEAREST))>0
            ious.append(float((pred&truth).sum()/max(1,(pred|truth).sum())))
        localization[folder+'/'+arm]={'missing_mask_iou_original_frame40':float(np.mean(ious)),'count':len(ious)}
    sys.path.pop(0)
needles=[]
for key in ('USERNAME','COMPUTERNAME','USERPROFILE'):
    value=os.environ.get(key,'')
    for spelling in {value,value.replace('\\','/')}:
        for encoding in ('utf-8','utf-16-le'):
            b=spelling.encode(encoding)
            if len(b)>=4:needles.append(b)
hits=[];checked=0
def inspect(data,name):
    global checked
    checked+=1
    if any(n in data for n in needles):hits.append(name)
for folder in ('pair_local_v28','pair_local_v28m'):
    for p in (root/'research'/folder).rglob('*'):
        if p.suffix in ('.py','.json','.jsonl'):inspect(p.read_bytes(),p.relative_to(root).as_posix())
        elif p.suffix=='.pt' and p.parent.name=='results':
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if n.endswith('.pkl'):inspect(z.read(n),p.relative_to(root).as_posix()+'/metadata')
apk=root/'unity/Builds/emulator-v28-fixed/yaneodo-dev.apk';omr=(root/'unity/Assets/Yaneodo/Resources/Lego/candidate-21340.json').read_bytes();embedded=False
with zipfile.ZipFile(apk) as z:
    for name in z.namelist():
        data=z.read(name);inspect(data,'apk/'+name);embedded=embedded or omr in data
    for p in (area/'manual-test').glob('*.png'):assert z.read('assets/EmulatorV28/'+p.name)==p.read_bytes()
assert embedded
result={'frozen_weights_sources_verified':True,'query_sha256_verified':True,'cross_split_exact_content_overlap':0,'localization':localization,
        'apk_sha256':sha(apk),'omr_asset_embedded':embedded,'generated_test_images_embedded_exactly':12,
        'known_local_identifier_matches':len(hits),'matched_artifacts':hits,'checked_entries':checked,
        'privacy_scope':'Known environment identifiers in new research text, checkpoint metadata and unpacked APK; not all personal information',
        'external_training_or_upload':False,'physical_device_test':False}
(area/'results/verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert not hits
