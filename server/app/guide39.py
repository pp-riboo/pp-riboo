from pathlib import Path
from tempfile import TemporaryDirectory
import json,subprocess,os,math
from threading import BoundedSemaphore
from typing import Literal
from fastapi import APIRouter,UploadFile,File,Form,HTTPException
from starlette.concurrency import run_in_threadpool
from .storage import normalize_image
from .truck_photo_parts import PRODUCT, STAGES, manual_matches
ROOT=Path(__file__).resolve().parents[2]
WORKER=BoundedSemaphore(1)
REVIEW_SITES = {
    'truck31146-step-11': ('wedge11', 'truck31146-repair-11', ['s11-gray-left', 's11-gray-right']),
    'truck31146-step-40': ('hood40', 'truck31146-repair-40', ['s40-side-cover']),
}

def checked_site_result(result, key):
    slot, asset, parts = REVIEW_SITES[key]
    def reject():
        raise HTTPException(503, 'Invalid 31146 site evidence')
    if (result.get('source') != 'model' or result.get('model_version') != 'truck-step61'
            or result.get('model_key') != key or result.get('can_advance') is not False
            or result.get('real_photo_validated') is not False
            or result.get('category') not in ('missing', 'misplaced', 'normal', 'uncertain')
            or not isinstance(result.get('reason'), str) or not result['reason'].strip()):
        reject()
    box = result.get('bbox')
    if result['category'] != 'uncertain' and box is None:
        reject()
    if box is not None:
        if not isinstance(box, dict) or any(type(box.get(k)) not in (float, int) or
                not math.isfinite(box[k]) for k in ('x', 'y', 'width', 'height')):
            reject()
        if (min(box['x'], box['y']) < 0 or min(box['width'], box['height']) <= 0 or
                box['x'] + box['width'] > 1.00001 or box['y'] + box['height'] > 1.00001):
            reject()
    correction = result.get('correction')
    motion = 'assemble'
    if result['category'] == 'misplaced':
        if key != 'truck31146-step-11':
            reject()
        slot, motion, parts = 'plate11', 'seat-long-plate', ['s11-long-plate']
    if result['category'] in ('missing','misplaced'):
        if (box is None or not isinstance(correction, dict) or correction.get('slot') != slot
                or correction.get('basis') != 'reviewed_site_comparison' or correction.get('model_key') != asset
                or correction.get('animation_key') != motion or correction.get('part_ids') != parts):
            reject()
    elif correction is not None:
        reject()
    return result
def catalog(q='',category=''):
    items=json.loads((ROOT/'unity/Assets/Yaneodo/Resources/catalog39.json').read_text(encoding='utf-8'))['items'];words=q.strip().casefold().split()
    return [x for x in items if (not category or x['category']==category) and all(w in (' '.join(str(v) for v in x.values())).casefold() for w in words)]
def infer(settings,data,mode,key=''):
    if not WORKER.acquire(blocking=False):raise HTTPException(503,'Photo analysis is busy; please retry')
    try:return _infer(settings,data,mode,key)
    finally:WORKER.release()

def _infer(settings,data,mode,key=''):
    if mode == 'assist' and key in REVIEW_SITES:
        worker = ROOT / 'research/truck_step61/worker.py'
        if not worker.is_file():
            raise HTTPException(503, '31146 inspection is not prepared')
    elif mode == 'assist' and key == 'truck31146-real-review':
        portable = ROOT / 'models/truck-real-v60/infer.py'
        worker = portable if portable.is_file() else ROOT / 'research/truck_real_v60/run.py'
        ready = worker.parent/'model.json' if worker == portable else worker.parent/'private/freeze.json'
        if not ready.is_file():
            raise HTTPException(503, 'Local real-photo research model is not prepared')
    elif mode == 'loose':
        if key != PRODUCT:
            raise HTTPException(422, 'Unsupported loose-part catalog')
        bundle = Path(os.environ.get('RIBOO_31146_RANKER_DIR', ROOT/'tmp/loose-ranker'))
        if not (bundle/'catalog.json').is_file():
            raise HTTPException(503, 'Local loose-part model is not installed')
        worker = Path(__file__).with_name('loose_part_worker.py')
    elif mode == 'parts':
        if key != PRODUCT:
            raise HTTPException(422, 'Part lookup is not available for this product')
        worker = Path(__file__).with_name('truck_parts_worker.py')
    else:
        area = ROOT / 'research/guide_v40'
        if mode == 'assist':
            common = ROOT / 'research/guide_v39'
            common_records = json.loads((common / 'records.json').read_text())['records']
            if any(row['model_key'] == key for row in common_records):
                area = common
            if not (area / 'results/frozen.json').is_file():
                raise HTTPException(503, 'Photo model is not prepared')
            records = json.loads((area / 'records.json').read_text())['records']
            if not any(row['model_key'] == key for row in records):
                raise HTTPException(422, 'This stage has no photo model yet')
        worker = (Path(__file__).with_name('truck_step_geometry.py')
                  if mode == 'assist' and key in STAGES else area / 'infer.py')
    with TemporaryDirectory(prefix='guide39-',dir=settings.data_dir) as folder:
        src=Path(folder)/'photo.jpg';out=Path(folder)/'result.json';src.write_bytes(data)
        default_python = ROOT/'.venv-gpu'/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        cmd=[os.environ.get('PHOTO_PYTHON',str(default_python)),'-B','-X','utf8',str(worker),mode,'--image',str(src),'--output',str(out),'--key',key]
        env=dict(os.environ,HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
        try:r=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,timeout=90,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except subprocess.TimeoutExpired:raise HTTPException(503,'Photo analysis timed out')
        except OSError:raise HTTPException(503,'Local photo worker is not available')
        if r.returncode or not out.exists():raise HTTPException(503,'Photo analysis unavailable')
        try:
            result=json.loads(out.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            raise HTTPException(503,'Invalid analysis contract')
        if not isinstance(result,dict) or result.get('can_advance') is not False:raise HTTPException(503,'Invalid analysis contract')
        if mode == 'loose':
            primary,following,extra=(result.get(k) for k in ('candidate_ids','next_ids','alternative_ids'))
            if (result.get('model_version')!='31146-loose-parts-1' or result.get('scope')!='isolated_part'
                    or result.get('product_number')!=PRODUCT or result.get('source')!='model'
                    or type(result.get('auto_show')) is not bool or not all(isinstance(k,list) for k in (primary,following,extra))
                    or len(extra)>3 or any(not isinstance(v,str) or not v.isascii() or not v.isalnum() or len(v)>12 for v in primary+following+extra)
                    or len(set(primary+following+extra))!=len(primary+following+extra)
                    or not ((result.get('status')=='candidates' and len(primary)==len(following)==3) or
                            (result.get('status')=='uncertain' and not (primary or following or extra or result['auto_show'])))):
                raise HTTPException(503,'Invalid loose-part response')
            return {k:result[k] for k in ('model_version','scope','product_number','source','status','auto_show',
                                           'candidate_ids','next_ids','alternative_ids','can_advance')}
        if mode == 'assist' and key in REVIEW_SITES:
            return checked_site_result(result, key)
        if key == 'truck31146-real-review':
            score = result.get('error_score')
            if (result.get('model_key') != key or result.get('source') != 'model' or
                result.get('category') != 'uncertain' or result.get('real_photo_validated') is not False or
                result.get('correction') is not None or result.get('bbox') is not None or result.get('part_matches') != [] or
                not isinstance(score, (int,float)) or not math.isfinite(score) or not 0 <= score <= 1):
                raise HTTPException(503, 'Unvalidated real-photo result cannot authorize a repair')
        if mode == 'parts' and (result.get('source') != 'model' or result.get('product_number') != key
                                or not result.get('model_version') or not isinstance(result.get('visible_parts'), list)):
            raise HTTPException(503,'Invalid part analysis result')
        return result
def router(settings,auth):
    route=APIRouter()
    @route.get('/v1/guide-search',dependencies=auth)
    def search(q:str='',category:str=''):
        return dict(items=catalog(q[:100],category),scope='registered_catalog_only')
    async def upload(image):
        if not settings.enable_guide_assist:raise HTTPException(503,'Local photo features are disabled')
        raw=await image.read(settings.max_upload_bytes+1)
        if len(raw)>settings.max_upload_bytes:raise HTTPException(413,'Image too large')
        return normalize_image(raw,image.content_type,settings.max_image_pixels)[0]
    @route.post('/v1/guide-search/photo',dependencies=auth)
    async def photo(image:UploadFile=File(...)):
        data=await upload(image);return await run_in_threadpool(infer,settings,data,'search')
    @route.post('/v1/guide-parts/photo', dependencies=auth)
    async def find_parts(image: UploadFile = File(...), product_number: str = Form(...),
                         input_origin: Literal['camera','gallery','diagnostic_synthetic','unspecified'] = Form('unspecified')):
        if product_number != PRODUCT:
            raise HTTPException(422, 'Part lookup is not available for this product')
        data = await upload(image)
        result = await run_in_threadpool(infer, settings, data, 'parts', product_number)
        matches = manual_matches(result)
        return dict(source=result['source'], model_version=result['model_version'], product_number=product_number,
                    status='candidates' if matches else 'uncertain', part_matches=matches,
                    input_origin=input_origin, real_photo_validated=False, can_advance=False)
    @route.post('/v1/guide-parts/loose', dependencies=auth)
    async def loose_part(image:UploadFile=File(...),product_number:str=Form(...)):
        if product_number!=PRODUCT:raise HTTPException(422,'Unsupported loose-part catalog')
        data=await upload(image)
        return await run_in_threadpool(infer,settings,data,'loose',product_number)
    @route.post('/v1/guide-assist',dependencies=auth)
    async def check(image: UploadFile = File(...), model_key: str = Form(...),
                    input_origin: Literal['camera','gallery','diagnostic_synthetic','unspecified'] = Form('unspecified')):
        data = await upload(image)
        result = await run_in_threadpool(infer, settings, data, 'assist', model_key)
        if model_key in STAGES:
            result['part_matches'] = manual_matches(result, model_key)
        return {**result, 'input_origin': input_origin}
    return route
