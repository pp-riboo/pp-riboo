"""Freeze the human-reviewed public camera photographs before category scores are inspected."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
from PIL import Image
from acquire import HERE, read, save

# Reviewed photographs. Rejections included diagrams, indistinct objects,
# duplicate creators or displays, uncertain labels and extraneous people.
REVIEWED = {
    "origami":[3016851,22971214,23845161,6416134,20973177,25106009,14302752,57171226,2648353,
               3244373,91646708,146556694,47457086,10698293,58304183,110613730,154519706,170545931],
    "lego":[85836522,70106722,41336546,66537013,37655384,22187978,89155880,89137582,755238,
            33361914,33260594,33801963,189115706,24336101,87251143,104851892,64715891,61219838],
    "other":[151402517,37250366,55403901,32460286,4587679,153463146,48367959,46727429,43968435,
             111078739,19576239,35221134,88609953,77741710,39328813,20355126,38262608,155228844],
}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    if (HERE/"frozen.json").exists():
        raise ValueError("Independent set already locked")
    sources={r['id']:r for r in read(HERE/'catalog.json')}
    selected=[(p,k) for k,ids in REVIEWED.items() for p in ids]
    assert len({p for p,k in selected})==len(selected)==54
    rng=random.Random(540042);rng.shuffle(selected)
    previous=read(HERE.parent/"v52_photos/attribution.json")
    previous_ids={str(r["id"]) for r in previous}
    previous_sha1={r["original_sha1"] for r in previous}
    previous_artists={r["creator"].casefold() for r in previous}
    (HERE/'images').mkdir(exist_ok=True)
    inputs=[];labels=[];credits=[];authors=set()
    for n,(p,category) in enumerate(selected,1):
        row=sources[p];artist=row["artist"]
        assert row["label"]==category and str(p) not in previous_ids and row["original_sha1"] not in previous_sha1
        assert artist.casefold() not in previous_artists and artist.casefold() not in authors
        authors.add(artist.casefold())
        name=f'frame-{n:03}';path=HERE/'images'/(name+'.jpg')
        shutil.copyfile(HERE/'candidates'/(str(p)+'.jpg'),path)
        with Image.open(path) as im:
            assert im.mode=='RGB' and not im.getexif() and 'icc_profile' not in im.info
        group='creator-'+hashlib.sha256(artist.encode('utf8')).hexdigest()[:12]
        inputs.append(dict(id=name,image=path.relative_to(HERE).as_posix(),sha256=sha(path)))
        labels.append(dict(id=name,label=category,source_group=group,commons_id=p,
            rationale=row['category']+'; manual visual review of real object photograph'))
        credits.append(dict(id=name,commons_id=p,title=row['title'],creator=artist,credit=row['credit'],
            source=row['source'],original_sha1=row['original_sha1'],license=row['license'],license_url=row['license_url'],
            changes='Resized and JPEG re-encoded after EXIF orientation; embedded metadata removed. Same file license applies.'))
    assert len({r['sha256'] for r in inputs})==len(inputs)
    save(HERE/'inputs.json',inputs);save(HERE/'labels.json',labels);save(HERE/'attribution.json',credits)
    # Store only the 54 licensed and reviewed records. Discovery finds a larger
    # set whose photographs and strings can include personal material.
    save(HERE/'catalog.json',[sources[p] for p,k in selected])
    save(HERE/'frozen.json',dict(scope='external category evaluation only',counts=dict(Counter(r['label'] for r in labels)),
        source_groups=len(authors),source='Wikimedia Commons',released_training_input=False,
        prior_project_wikimedia_attribution_overlap=dict(page_id=0,original_sha1=0,exact_creator=0),
        private_or_user_photographs=0,faces_or_identifying_documents_detected_by_visual_review=0,
        normalization='rgb, upright, max side 560; camera metadata removed',files={
            n:sha(HERE/n) for n in ('inputs.json','labels.json','attribution.json','catalog.json','finalize.py')},
        limitations=['18 per class; convenience sample of recognizable objects',
            'Platform may have contributed photos to generic backbone pretraining; training catalog of the backbone is unavailable',
            'shape and lighting distributions differ from handheld step-by-step assembly and folding']))
    print('independent set locked',sha(HERE/'frozen.json'))

if __name__=='__main__':main()
