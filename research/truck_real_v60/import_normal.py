"""Read only user-selected ZIP images; keep RGB crops and anonymous local IDs."""
import argparse,json,re,sys,zipfile
from io import BytesIO
from pathlib import Path
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'truck_real_v59'))
from intake import object_crop

def main():
    ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path);args=ap.parse_args()
    private=HERE/'private';private.mkdir(exist_ok=True)
    if (private/'normal-intake.json').exists():raise SystemExit('Intake already exists; do not overwrite labels or frozen evidence.')
    records=[]
    with zipfile.ZipFile(args.archive) as z:
        entries=[i for i in z.infolist() if not i.is_dir() and '__MACOSX' not in i.filename and '/._' not in i.filename and re.search(r'IMG_\d+[^/]*\.png$',i.filename)]
        entries.sort(key=lambda i:int(re.search(r'IMG_(\d+)',i.filename)[1]))
        if not 1<=len(entries)<=1000:raise ValueError('Unexpected image count')
        for n,entry in enumerate(entries,1):
            if entry.file_size>35_000_000:raise ValueError('Unexpected image size')
            with Image.open(BytesIO(z.read(entry))) as image:
                if image.width*image.height>64_000_000:raise ValueError('Unexpected dimensions')
                crop,box=object_crop(image)
            key=f'n{n:03d}';crop.save(private/(key+'.png'))
            records.append(dict(id=key,capture_number=int(re.search(r'IMG_(\d+)',entry.filename)[1]),label=0,step=None,box=box,file=key+'.png'))
    (private/'normal-intake.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print({'normal_photos':len(records),'manual_steps_assigned':0})

if __name__=='__main__':main()
