"""Read publisher's test archive in memory. Keep only normalized local evaluation inputs."""
from pathlib import Path, PurePosixPath
from io import BytesIO
from urllib.request import urlopen,Request
import zipfile, hashlib, json
import sys
from PIL import Image

HERE=Path(__file__).resolve().parent
URL='https://www.tramacsoft.com/wp-content/uploads/2022/12/brickognize_dataset.zip'
def dump(path,v):path.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8')

def main():
    with urlopen(Request(URL,headers={'User-Agent':'public-testing'}),timeout=60) as reply: data=reply.read(72_000_001)
    if len(data)!=67_138_829:raise ValueError('Unexpected test archive size')
    with zipfile.ZipFile(BytesIO(data)) as z:
        js=[n for n in z.namelist() if n.lower().endswith('.json') and not '__MACOSX' in n]
        details=[];groups=[]
        local=HERE/'local-inputs';local.mkdir(exist_ok=True)
        for n in js:
            coco=json.loads(z.read(n));cats=coco.get('categories');ims=coco.get('images'); anns=coco.get('annotations')
            if not isinstance(cats,list) or not isinstance(ims,list) or not isinstance(anns,list):continue
            print(n, 'photos',len(ims),'regions',len(anns),'categories',[(c['id'],c.get('name')) for c in cats][:100],flush=True)
            details.append(dict(annotation_file=n,source_photos=len(ims),source_boxes=len(anns),categories=[dict(id=c['id'],name=c['name']) for c in cats]))
            byname={PurePosixPath(k).name:k for k in z.namelist() if not '__MACOSX' in k and k.lower().endswith(('.png','.jpg','.jpeg')) and k.startswith(n.split('/')[0]+'/')};catmap={c['id']:c['name'] for c in cats}
            for im in sorted(ims,key=lambda i:i['file_name'])[:20]:
                fname=PurePosixPath(im['file_name']).name
                options=[k for k in z.namelist() if PurePosixPath(k).name==fname and '__MACOSX' not in k]
                if len(options)!=1:
                    group=PurePosixPath(n).parent.parts
                    def shared_length(k):
                        p=PurePosixPath(k).parts
                        return next((j for j,(a,b) in enumerate(zip(group,p)) if a!=b),min(len(group),len(p)))
                    score=max(shared_length(k) for k in options); options=[k for k in options if shared_length(k)==score]
                if len(options)!=1:raise ValueError((n,fname,options))
                b=z.read(options[0]);h=hashlib.sha256(b).hexdigest();rgb=Image.open(BytesIO(b)).convert('RGB')
                assert rgb.size==(im['width'],im['height'])
                # Source metadata (including EXIF), biographies, absolute paths and original filename are never saved in image files.
                dest=local/(h[:24]+'.png');Image.frombytes('RGB',rgb.size,rgb.tobytes()).save(dest)
                with Image.open(dest) as sanitized:assert not sanitized.info
                groups.append(dict(group=n,source_image_id=im['id'],source_file=fname,path=dest.relative_to(HERE).as_posix(),source_sha256=h,width=im['width'],height=im['height'],boxes=[dict(annotation_id=a['id'],design_category=catmap[a['category_id']],bbox_xywh=a['bbox']) for a in anns if a['image_id']==im['id']]))
        dump(HERE/'inventory.json',dict(source=URL,archive_sha256=hashlib.sha256(data).hexdigest(),local_source_image_redistribution=False,files=details,rows=groups)); print('selected',len(groups))

if __name__=='__main__':main()
