"""Lock this part-only, previously seen identity diagnostic before scoring."""
import hashlib
import json
import sys
from pathlib import Path
from PIL import Image
from cad_sources import HERE, PROJECT, IDS
sys.path.insert(0,str(PROJECT/'research/pose_v6/.deps'))
import cv2
import numpy as np

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def overlap_screen(rows,v47):
    # Compare resized inner boxes against the old cropped photos of the same
    # identity. A large spatially consistent feature match signals a duplicate;
    # small/colorless shapes can have too little texture for this to certify independence.
    sift=cv2.SIFT_create(nfeatures=400)
    def get_features(path,box=None):
        image=np.array(Image.open(path).convert('L'))
        if box is not None:
            x,y,X,Y=np.rint(box).astype(int)
            image=image[y:Y,x:X]
        image=cv2.resize(image,(256,256))
        return sift.detectAndCompute(image,None)
    def good(a,b):
        if a[1] is None or b[1] is None or len(b[1])<2:
            return 0,0
        pairs=cv2.BFMatcher().knnMatch(a[1],b[1],k=2)
        pairs=[u for u,v in pairs if u.distance<.67*v.distance]
        if len(pairs)<4:
            return 0,0
        p=np.float32([a[0][u.queryIdx].pt for u in pairs])
        q=np.float32([b[0][u.trainIdx].pt for u in pairs])
        _,inliers=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2.)
        if inliers is None:
            return 0,0
        idx=inliers.ravel().astype(bool)
        return int(idx.sum()),float(cv2.contourArea(cv2.convexHull(p[idx]))/(256*256))
    result=[]
    for row in rows:
        features=get_features(HERE/row['image'],row['boxes'][0])
        pid=Path(row['member']).stem.split('_')[0]
        other=[v for v in v47 if v['part_id']==pid and v['domain']=='photo']
        assert other and {r['split'] for r in other}=={'train'}
        hits=[]
        for old in other:
            k,area=good(features,get_features(PROJECT/'research/parts_v47'/old['path']))
            hits.append(dict(id=old['path'],inliers=k,spatial_coverage=area,
                             flagged=k>=12 and area>=.12))
        result.append(dict(photo=row['id'],comparisons=hits))
    return result

def main():
    assert not (HERE/'part-diagnostic-lock.json').is_file()
    sample=read(HERE/'sample.json')['rows']
    rows=sample[24:]
    old=read(PROJECT/'research/parts_v47/manifest.json')
    assert len(rows)==12
    for key,oldkey in [('source_sha256','source_sha256'),('sha256','sha256'),('rgb_pixel_sha256','pixel_sha256')]:
        assert {r[key] for r in rows}.isdisjoint({r[oldkey] for r in old})
    loose=read(HERE/'train-loose.json')+read(HERE/'holdout-loose.json')
    assert {r['source_sha256'] for r in rows}.isdisjoint({r['source_sha256'] for r in loose})
    overlap=overlap_screen(rows,old)
    flagged={v['photo'] for v in overlap if any(o['flagged'] for o in v['comparisons'])}
    queries=[]
    for r in rows:
        if r['id'] in flagged:
            continue
        pid=Path(r['member']).stem.split('_')[0]
        assert pid in IDS and len(r['boxes'])==1
        for target in IDS:
            queries.append(dict(id=r['id'],image=r['image'],sha256=r['sha256'],requested_id=target))
    data=dict(protocol='Secondary exploratory single-part identity request and localization; all four part IDs in v47 train. Never for fit, promotion or threshold selection.',
        original_acquisition_intent=read(HERE/'sample-selection.json')['intended_role'],
        inputs=queries,
        labels=[dict(id=r['id'],verified_part=Path(r['member']).stem.split('_')[0],box=r['boxes'][0]) for r in rows if r['id'] not in flagged],
        labels_provenance='One generically labelled XML box in each frame. Explicit part number in source filename and manually confirmed shape against render.',
        overlap_screen=overlap,excluded_sorted=sorted(flagged),all_four_parts_seen_in_v47_training=True,
        no_exact_file_or_pixel_hash_in_v47=True,
        unknown_photo_session=True, independent_authors_or_earlier_v47_crop_excluded_with_certainty=False,
        score='Frozen gates. Positives correct only when accepted box IoU >=0.5. Negative if any accepted for absent requested part. Same-photo true CAD max score vs all other CAD max scores; ties count half for pairwise and fractionally for top1.',
        reference_sha256=sha(HERE/'part-references.json'),model_freezes={k:sha(PROJECT/'research'/v/'frozen.json') for k,v in [('v49','proposals_v49_native'),('v50','target_v50_calibrated'),('v51','real_v51')]},
        sources_sha256={k:sha(HERE/k) for k in ['part_protocol.py','part_diagnostic.py','cad_sources.py','part_references.py','sample.json','split-lock.json']})
    (HERE/'part-diagnostic-lock.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    print('photo positives',len(data['labels']),'wrong requests',len(queries)-len(data['labels']),'flagged',sorted(flagged))

if __name__=='__main__':
    main()
