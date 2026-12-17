"""Offline 31146 continuation. Only the existing anonymized Codex research crops are eligible.
Keep pixels, identifiers, paths, per-frame embeddings and projections in RAM.
"""
from source67 import A,P,sha,rd,filehash,src
from pathlib import Path
from collections import Counter, defaultdict
from types import SimpleNamespace as NS
import re,json,io,time,sys,os,numpy as np,cv2
from PIL import Image
R=A.parent
V=P/'v81'
SPLIT={'train':[3,4,6,7,9,11,12,16,31,40],'dev':[5,10,14,18,32],'hold':[1,8,13,15,17,19,27,39]}
MODES={'shift':[[9,1],[10,1],[11,1],[12,1],[16,1],[16,2],[17,1],[19,2]],
       'surface':[[11,2],[40,1]],'orientation':[[14,1],[27,1]]}
# Manual image review on the existing RGB contact sheet. Values are 256x256 letterboxed pixels.
# Boxes bound visible evidence ONLY. They are not true instance masks or exact missing labels.
ROIS={
 (9,1):{1:(67,103,142,152),4:(120,86,189,139)},
 (10,1):{1:(101,81,177,145),4:(86,94,169,158)},
 (11,1):{1:(82,95,133,139),2:(118,88,178,130)},
 (11,2):{1:(80,93,143,143),2:(124,82,189,137)},
 (12,1):{1:(15,108,110,192),2:(10,97,109,216),4:(137,50,236,139)},
 (14,1):{1:(46,95,100,148),2:(163,52,218,96)},
 (16,1):{1:(71,68,141,141),2:(125,64,203,129)},
 (16,2):{1:(68,63,133,139),2:(104,68,194,136)},
 (17,1):{1:(108,67,190,134),2:(52,76,158,156)},
 (19,2):{1:(99,73,158,147),2:(85,81,164,148)},
 (27,1):{1:(60,45,157,145),2:(111,37,208,141),3:(36,28,130,122),4:(23,18,155,153)},
 (40,1):{1:(46,127,111,183),2:(124,120,190,178),3:(40,126,108,184),4:(126,127,187,184)}}
PROTOCOL=dict(version=81,split=SPLIT,scope='31146 known truck step, newly added slots, one photo first',
 evidence='Weak real labels based on reviewed evidence regions and prior manual audit. These are group-level changes including movement, orientation and surface differences. No physical absence count is inferred.',
 mask='Predicted camera + CAD z-buffer visible instance masks. Exclude changed area from intact supervision. Small, misaligned and uncertain parts ignored unless supported.',
 independence='All views and error variants from the same step stay together. Same physical kit, earlier research has seen these images. Holdout is only for this continuation, not a new product trial. No filenames or stage indices as learned features. No same image as a normal reference.',
 ignore='39 ambiguous or final normals excluded. 21 wrong-side views without established evidence excluded from supervised labels. Never use the 41 normal as if it were a whole-step 40 answer.',
 controls='Separate synthetic clean, change, occluded and small controls. No step threshold, no automatic acceptance. Choose on development only. Silently replacing the original policy is disallowed.',
 variants=['frozen39','detail','joint','fusion'],metrics=['clean alerts','visible group top1','guarded group top1','point in evidence ROI','retake','missed hidden controls'],
 privacy='Private derivative folder only. No writes of real pixels, private IDs, EXIF or paths. No telemetry, cloud, public upload or app inclusion of private records.',automatic=False)
def blob(p,b):
    assert p.resolve()==p and p.is_relative_to(V)
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        if filehash(p)!=sha(b):raise ValueError('Locked: '+p.name)
        return
    with p.open('xb')as f:f.write(b)
def freeze(p,z):
    blob(p,json.dumps(z,sort_keys=True,indent=1,ensure_ascii=False,allow_nan=False).encode())
def archive81(p,**kw):
    buf=io.BytesIO();np.savez_compressed(buf,**kw);blob(p,buf.getvalue())
def high(key):
    assert re.fullmatch('n[0-9]{3}|s[0-9]{2}-c[0-9]+-v[0-9]+',key)
    p=R/('truck_real_v60/private'if key.startswith('n')else'truck_real_v59/private/photos')/(key+'.png')
    assert p.resolve()==p and not p.is_symlink()
    with Image.open(p,formats=['PNG'])as x:
        assert not x.info and not x.getexif() and max(x.size)<=720 and x.mode=='RGB'
        return np.asarray(x).copy()
def approved():
    f=R/'truck_step61/private/photo-manual-audit.json'
    assert f.resolve()==f
    a=json.loads(f.read_text('utf-8-sig'))
    assert str(a['manual_pdf_id'])=='6497655'
    assert len(a['normal'])==95 and len(a['wrong'])==50
    seen=set();out=defaultdict(dict)
    for n in a['normal']+a['wrong']:
        key=n['id']
        assert key not in seen
        seen.add(key)
        if 'candidate_steps'in n:
            if n['step_status']!='single_visible_step':continue
            step,=n['candidate_steps'];kind='normal';box=None;case=None
        else:
            if n['status']!='visible_difference':continue
            step=n['filename_step'];case=n['filename_case']
            kind,=[k for k,v in MODES.items()if [step,case]in v]
            box=np.array(ROIS[step,case][n['view']],dtype='f')*1.5
        split,=[k for k,v in SPLIT.items()if step in v]
        out[split][key]=NS(step=step,stage='truck-%02d'%step,kind=kind,case=case,box=box)
    assert sum(len(a)for a in out.values())==85
    return out
def seal():
    parts=approved();seen=set();counts={}
    for z,group in parts.items():
        counts[z]=dict(Counter(x.kind for x in group.values()))
        for name in group:
            digest=sha(high(name).tobytes())
            assert digest not in seen
            seen.add(digest)
    assert len(seen)==85
    assert sum(v.get('normal',0)for v in counts.values())==56 and sum(len(g)for g in ROIS.values())==29
    assert sum(map(len,SPLIT.values()))==len(set(sum(SPLIT.values(),[])))
    freeze(V/'protocol.json',dict(scheme=PROTOCOL,counts=counts,verified_no_identical_crops=True,implementation=src('lab81')))
    print('Sealed',counts,flush=True)
def fetch(z,labels=True):
    assert z in SPLIT
    assert rd(V/'protocol.json')['implementation']==src('lab81')
    from query37 import earlier37,model37
    from expected38 import recovered38,offered38
    from observe28 import canvas28
    names=earlier37(True)
    entry=offered38('past')
    table=approved()[z]
    got=0
    for step in SPLIT[z]:
        stage='truck-%02d'%step
        cam=recovered38('past',stage)
        for j,i in enumerate(cam['indices']):
            k=names[entry.ids[i]]
            if k not in table:continue
            assert entry.target[i]==stage==table[k].stage
            rgb=high(k)
            x,meta=canvas28(rgb)
            pose={a:v[j:j+1]for a,v in cam.items()if a!='indices'}
            got+=1
            yield NS(stage=stage,hi=rgb,x=x,meta=meta,pose=pose,truth=table[k]if labels else None)
    assert got==len(table)
if __name__=='__main__':seal()
