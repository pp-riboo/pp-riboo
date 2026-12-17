"""Freeze the phone experiment before optimization. No pilot results or test labels."""
from pathlib import Path
import json,hashlib,re,sys
from collections import Counter
from atlas84 import P,M,src,json84,filehash,rd
from twins89 import F
A89=P/'v89'
RUN=A89/'offline'
ROLES=P/'v88/pilot-policy.json'
WEIGHTS=M/'android/Selected86.bytes'
baseline=rd(M/'phone-locked.json')
def stable(text):return hashlib.sha256(('reserved-kit-exp-89-v1/'+text).encode()).hexdigest()
def reserve():
    # Never use assigned 88 pilot steps or illustrations to fit, choose or retest a checkpoint.
    rows=rd(P/'v88/products.json')['items'];seen=rd(ROLES)['evaluation']
    demos={x['key']for x in rd(P/'v88/examples/selected.json')['records']}
    previous={m['product']:z for z,group in rd(P/'v39/reserve.json')['sets'].items()for m in group}
    indexed=rd(P/'v82/design.json')['roles']
    assert all([q['geometry']for q in v]==indexed[k]for k,v in rd(P/'v39/reserve.json')['sets'].items())
    new={}
    for num in sorted(seen):
        if num in previous:continue
        options=[x for x in rows if x['stage'].split('-')[1]==num and x['total']>=3 and
                 len(x['slots'])>=1 and not any(x['uncertain'])and x['stage']not in demos and x['stage']not in seen[num]]
        # Select a fixed mixture with up to 3 duplicate-design steps, then up to 3 other steps.
        a=[x['stage']for x in options if len(set(x['parts']))<len(x['parts'])]
        first=sorted(a,key=stable)[:3]
        tail=sorted([x['stage']for x in options if x['stage']not in first],key=stable)
        new[num]=first+tail[:max(0,6-len(first))]
    keys=[k for v in new.values()for k in v]
    assert len(new)==16 and len(keys)==len(set(keys))and not set(keys)&demos and all(new.values())
    assert not set(keys)&{v for l in seen.values()for v in l}
    return new
def plan():
    assert baseline['cut']==.9136403 and not baseline['average']
    assert WEIGHTS.read_bytes()==(M/'android/Compare85.bytes').read_bytes()
    assert baseline['android']['Selected86']==filehash(WEIGHTS)
    assert not {q for db in rd(F/'protocol.json')['groups'].values() for q in db}&set(rd(M/'rehearsal/protocol.json')['partition']['hold'])
    return dict(baseline=filehash(WEIGHTS),camera=filehash(M/'android/Mask84.bytes'),locked=filehash(M/'phone-locked.json'),
        group_protocol=filehash(F/'protocol.json'),threshold=baseline['cut'],flip=False,seeds=[89753,89759,89767],updates=475,lr=.000082,
        experiment='One eight-class 24px comparison model. Start at the deployed 85/86 checkpoint. Freeze normalization and the first three convolutional blocks. No change in segmentation, mesh, camera alignment or thresholds. Same-label replay, frozen teacher inheritance, and training-only weak real groups in both arms. Compare independent scores to an additional within-view margin between matching target and intact sibling. Hold physical-coverage uncertainty. Average end weights over three seeds per arm before comparing, never pick a lucky epoch.',
        roles='Train/dev only on archived 85/86 camera crops, new paired 31146 siblings and old OMR replay. Training and validation roles by historical partition. Real development data used for safety checks, no personal frames persisted. No old test split is read by the training driver.',
        qualification='Keep current model unless all gates hold. No added normal, occlusion, erroneous-location or real-group false alerts on original dev, handheld dev and twin dev. No lost omission or small hits on these three sets, retain other structural hits on both original and handheld sets. Require a strict gain in twin exact-location and total omission hits. Original real dev weak group hits cannot fall. Prefer the twin arm only if qualified and at least as many strict hits as a qualified control. No automatic shipping. Fresh synthetic evaluation is post-lock and cannot reselect a model.',
        blind=reserve(),blind_views=[1,4,6,8,11],seed_protocol='sha256 reserved-kit-exp-89-v1; each predefined stage/view gets a new synthetic scene. Camera and slot selection use geometry only. Use both clean and removed views, score the same native code for baseline, control and challenger. IoU >=0.50 and exact occurrence. No new training or choice using results.',
        limit='No claim of entirely unseen products across every historical experiment or physical generalization. Fresh product families relative to the v39 and v82 roles and this training, not an independent real photo test.')
def main():
    record=plan();json84(A89/'rules.json',record)
    print('scope',len(record['blind']),sum(len(v)for v in record['blind'].values()),'steps, cutoff',record['threshold'],'seeds',len(record['seeds']))
if __name__=='__main__':main()
