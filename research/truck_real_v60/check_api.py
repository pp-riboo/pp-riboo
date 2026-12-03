"""Exercise actual GPU inference with user-supplied full photos, no fixtures."""
import argparse,json,re,sys,zipfile
from io import BytesIO
from PIL import Image, ImageOps
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'server'))
from fastapi.testclient import TestClient
from app.main import create_app
from app.config import Settings

def member(z,pattern):
    matches=[i for i in z.infolist() if '__MACOSX' not in i.filename and '/._' not in i.filename and re.search(pattern,i.filename)]
    if len(matches)!=1:raise ValueError('Ambiguous capture')
    return z.read(matches[0])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('normal',type=Path);ap.add_argument('wrong',type=Path);args=ap.parse_args()
    with zipfile.ZipFile(args.normal) as n,zipfile.ZipFile(args.wrong) as w:
        samples=[('normal-full',member(n,r'IMG_8105[^/]*\.png$'),'truck31146-real-review'),
                 ('wrong-full',member(w,r'wrong_18\(2\)-2\.png$'),'truck31146-real-review'),
                 ('normal-other-view',member(n,r'IMG_8106[^/]*\.png$'),'truck31146-real-review'),
                 ('step02-normal',member(n,r'IMG_7967[^/]*\.png$'),'truck31146-step-02')]
    scratch=HERE/'private/api-scratch';scratch.mkdir(exist_ok=True);out=[]
    with TestClient(create_app(Settings('sqlite://',scratch,enable_guide_assist=True))) as client:
        for label,raw,key in samples:
            # Mirror the Android gallery path: bounded decode, orientation, downsample, metadata-free JPEG.
            with Image.open(BytesIO(raw)) as source:
                im=ImageOps.exif_transpose(source).convert('RGB');im.thumbnail((1600,1600))
                encoded=BytesIO();im.save(encoded,format='JPEG',quality=94);raw=encoded.getvalue()
            response=client.post('/v1/guide-assist',data={'model_key':key,'input_origin':'gallery'},files={'image':('capture.jpg',raw,'image/jpeg')})
            result=response.json();assert response.status_code==200,result
            assert result['can_advance'] is False and result['real_photo_validated'] is False
            if key.endswith('review'):
                assert result['category']=='uncertain' and result['correction'] is None and result['part_matches']==[]
            out.append(dict(case=label,http=response.status_code,result=result))
    assert not list(scratch.rglob('photo.jpg'))
    (HERE/'private/full-photo-api.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps([{'case':r['case'],'http':r['http'],'category':r['result']['category'],'can_advance':r['result']['can_advance']} for r in out]))

if __name__=='__main__':main()
