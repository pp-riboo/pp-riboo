"""Reserve remaining public test photos. Never use them as training or development data."""
from acquire10 import *
from omrget10 import O
CAR=O/'audi'
ROOT19=R/'alignment_v19/public/mobilebrick/test/audi'
PDFCAR=O/'audi-76897.pdf'
def filenames():
    excluded=set()
    for p in [R/'alignment_v19/source/acquisition.json',R/'multiview_v29/source/acquisition.json',
              R/'category_v55_scenecheck/selection.json',R/'category_v55_scenecheck/staging/geometry.json']:
        excluded.update(re.findall(r'test/audi/image/[0-9]+[.]jpg',p.read_text(encoding='utf8')))
    ff=sorted(Path(q).stem for q in ROWS if q.startswith('test/audi/image/')and q not in excluded)
    assert len(ff)==17 and len(excluded)==28
    return ff
def retrieve():
    assert sha09(PDFCAR)=='fa983114ba339e0a0885f9e5e30cef440c03aa34a60926e3b852b8abc4c10462'
    files=filenames()
    rows=[ROWS[f'test/audi/{f}/{n}.{e}']for n in files for f,e in [('image','jpg'),('pose','txt'),('intrinsic','txt'),('mask','png')]]
    plan=ranges10(rows)
    assert len(rows)==68 and sum(j[1]-j[0]+1 for j in plan)<67000000
    frozen_file(CAR/'plan.json',dict(files=files,source=sha09(IDX),archive=URL,
        use='Research evaluation only. New photo IDs from a previously seen car, no independent assembly faults. Exclude 28 earlier acquisitions. Do not train or adjust thresholds with these photos. Use masks, meshes and pose only for scoring after final forecasts. Strip image metadata. No personal inputs.',
        actors='Public MobileBrick test/audi, LDraw OMR 76897-1 car. Official instructions pdf pages 67–70 checked separately. No sticker inference.',
        code=sha09(A/'audiget10.py'),acquisition=sha09(A/'acquire10.py')))
    print('reserved frames',len(files),'archive bytes',sum(j[1]-j[0]+1 for j in plan),flush=True)
    if '--plan'in sys.argv:return
    with ThreadPoolExecutor(4)as pool:list(pool.map(fetch10,plan))
    frozen_file(CAR/'photos.json',dict(plan=sha09(CAR/'plan.json'),hashes={q['name']:sha09(path10(q))for q in rows}))
    print('downloaded',len(files),flush=True)
if __name__=='__main__':
    try:retrieve()
    except (urllib.error.URLError,ConnectionError,TimeoutError)as e:print('access failed',type(e).__name__,getattr(e,'code',0));sys.exit(2)
