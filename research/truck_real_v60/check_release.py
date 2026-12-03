"""Manual-reviewed real examples; compare packaged and original model numerically."""
import argparse, importlib.util,json,re,sys,zipfile
from io import BytesIO
from pathlib import Path
from PIL import Image,ImageOps
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
from run import predict
sys.path.insert(0,str(ROOT/'dist/truck-real-v60'))
spec=importlib.util.spec_from_file_location('portable60',ROOT/'dist/truck-real-v60/infer.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def main():
    p=argparse.ArgumentParser();p.add_argument('normal',type=Path);p.add_argument('wrong',type=Path);args=p.parse_args()
    cases=[('stage02-normal','normal',r'IMG_7967[^/]*\.png$',5,'Long light-gray plate is present on red bracket.'),
           ('stage11-normal','normal',r'IMG_8018[^/]*\.png$',10,'Two light-gray wedges flank the long plate beside front fenders.'),
           ('stage11-error','wrong',r'wrong_11\(2\)-1\.png$',10,'Gray wedges absent at visible black interface.'),
           ('hood-covered-later-stage','normal',r'IMG_8145[^/]*\.png$',27,'Red side cover is present; wheels already fitted, so NOT an exact stage40 normal pair.'),
           ('stage40-error','wrong',r'wrong_40(?:\(1\))?-1\.png$',27,'Side studs exposed where stage40 adds red smooth cover.')]
    net=module.Predictor('cuda');out=[]
    with zipfile.ZipFile(args.normal) as normal,zipfile.ZipFile(args.wrong) as wrong:
        for key,kind,pattern,page,note in cases:
            archive=normal if kind=='normal' else wrong
            found=[i for i in archive.infolist() if '__MACOSX' not in i.filename and '/._' not in i.filename and re.search(pattern,i.filename)]
            assert len(found)==1,key
            with Image.open(BytesIO(archive.read(found[0]))) as image:
                im=ImageOps.exif_transpose(image).convert('RGB');im.thumbnail((1600,1600));stream=BytesIO();im.save(stream,format='JPEG',quality=94)
            with Image.open(BytesIO(stream.getvalue())) as image:
                actual=net.predict(image);old=predict(image)
            delta=abs(actual['error_score']-old['error_score']);assert delta<1e-5,(key,delta)
            assert actual['can_advance'] is False and actual['correction'] is None
            out.append(dict(case=key,manual_page=page,manual_observation=note,result=actual,original_error_score=old['error_score'],absolute_difference=delta))
    (HERE/'private/manual-release-check.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'reviewed_examples':len(out),'max_output_difference':max(x['absolute_difference'] for x in out),'automatic_approvals':0,'results':[{'case':x['case'],'score':x['result']['error_score'],'status':x['result']['category']} for x in out]}))

if __name__=='__main__':main()
