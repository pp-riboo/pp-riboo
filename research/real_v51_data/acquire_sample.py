"""Sparse sample, preserve only sanitized pixels and selected box fields."""
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from PIL import Image
from inspect_archive import HERE, archive, member, read_json, write

def digest(data):
    return hashlib.sha256(data).hexdigest()

def select(items):
    names = {r['name']: r for r in items}
    photos = [r for r in items if re.fullmatch(r'photos/\d+/.+\.jpg',r['name'],flags=re.I) and
              'test' not in r['name'].lower() and
              str(Path(r['name']).with_suffix('.xml')).replace('\\','/') in names]
    # Original camera frames only for multi-piece scenes. Spread sampling across
    # capture blocks rather than taking sequential images of the same arrangement.
    count = Counter()
    seen = set()
    chosen = []
    for row in sorted(photos,key=lambda r:digest(('real-v51-loose:'+r['name']).encode())):
        m = re.fullmatch(r'photos/(\d+)/IMG_(\d{8})_(\d\d)(\d\d)\d\d\.jpg',row['name'],re.I)
        if not m or int(m[1]) < 2 or row['compressed']>4_200_000:
            continue
        key = (m[2], m[3], int(m[4])//3)
        bucket = min(8, int(m[1]))
        if key in seen or count[bucket]>=5:
            continue
        count[bucket]+=1
        seen.add(key)
        chosen.append(row['name'])
        if len(chosen)==24:
            break
    for part in ['3022','3031','41682','99206']:
        options = [r['name'] for r in photos if re.match(f'^photos/1/{part}_(no_)?flash_',r['name'])]
        chosen.extend(sorted(options,key=lambda n:digest(('v51-part:'+n).encode()))[:3])
    return chosen

def main():
    if (HERE/'split-lock.json').exists() or (HERE/'sample.json').exists():
        raise SystemExit('Acquisition already recorded. Use verify_sources.py to verify the reviewed files.')
    chosen = select(read_json(HERE/'inventory.json'))
    write('sample-selection.json',dict(source_doi='10.34808/anq4-rn44', filenames=chosen, selection_before_decoding=True,
          intended_role='additional training, never independent evaluation', excluded_paths_containing='test'))
    source,zf=archive()
    rows=[]
    (HERE/'photos').mkdir(exist_ok=True)
    for n,filename in enumerate(chosen):
        xmlname = Path(filename).with_suffix('.xml').as_posix()
        xb=member(source,zf.getinfo(xmlname))
        data=member(source,zf.getinfo(filename))
        doc=ET.fromstring(xb)
        im=Image.open(io.BytesIO(data))
        size=(int(doc.findtext('size/width')),int(doc.findtext('size/height')))
        # Reject ambiguous annotations, no camera EXIF in outputs.
        if size!=im.size:
            print('size mismatch',n,flush=True)
            continue
        boxlist=[]
        for obj in doc.findall('object'):
            if obj.findtext('name').lower().strip()!='lego':raise ValueError('Unexpected label')
            b=obj.find('bndbox')
            # Conservative union of VOC one-based inclusive and common zero-based
            # conventions; for background extraction a safe exterior is sufficient.
            x1,y1,x2,y2=[int(float(b.findtext(k))) for k in ['xmin','ymin','xmax','ymax']]
            boxlist.append([max(0,x1-1),max(0,y1-1),min(size[0],x2+1),min(size[1],y2+1)])
        target=tuple(max(1,round(v*640/max(size))) for v in size)
        image=im.convert('RGB').resize(target,Image.Resampling.LANCZOS)
        path=HERE/'photos'/f'{n:03}.png'
        clean=Image.frombytes('RGB',target,image.tobytes())
        clean.save(path)
        assert not Image.open(path).getexif()
        boxes=[[x1*target[0]/size[0],y1*target[1]/size[1],x2*target[0]/size[0],y2*target[1]/size[1]] for x1,y1,x2,y2 in boxlist]
        rows.append(dict(id=f'{n:03}',image=path.relative_to(HERE).as_posix(),member=filename,
             sha256=digest(path.read_bytes()),source_sha256=digest(data),xml_sha256=digest(xb),
             rgb_pixel_sha256=digest(clean.tobytes()),raw_size=size,size=target,boxes=boxes,annotated_class='lego',
             part_id_verified=False,license='CC BY 4.0',xml_name=xmlname))
        write('sample-partial.json',rows)
        print('acquire',n+1,'/',len(chosen),'boxes',len(boxes),flush=True)
    write('sample.json',dict(rows=rows,original_sources_reencoded=True,original_exif_persisted=False,
        transfer_bytes=source.bytes_read))

if __name__=='__main__':
    main()
