"""Opt-in local experimental jobs. Photo registration never advances a guide."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from uuid import uuid4
import json,os,re,subprocess,time,math,hashlib
from fastapi import APIRouter,File,Form,UploadFile,HTTPException
from .storage import normalize_image
ROOT=Path(__file__).resolve().parents[2]
def validate_pose(d,key,digest=None):
    if d.get('schema_version')!=1 or d.get('model_key')!=key or d.get('can_advance') is not False:raise ValueError('Invalid pose identity')
    if d.get('status') not in ('candidate','manual_required'):raise ValueError('Invalid pose status')
    if not isinstance(d.get('asset_sha256'),str) or not re.fullmatch('[0-9a-f]{64}',d['asset_sha256']):raise ValueError('Missing asset hash')
    if digest is not None and d['asset_sha256']!=digest:raise ValueError('Model asset changed')
    if d.get('width',0)<32 or d.get('height',0)<32 or d.get('diameter',0)<=0:raise ValueError('Invalid image or scale')
    if not math.isfinite(d['diameter']):raise ValueError('Invalid scale')
    for name,n in [('center',3),('rotation',9),('translation',3),('intrinsic',9)]:
        a=d.get(name,[])
        if name!='center' and d['status']=='manual_required' and not a:continue
        if len(a)!=n or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in a):raise ValueError('Invalid pose numbers')
    if d['status']=='candidate':
        k=d['intrinsic']
        if k[0]<=0 or k[4]<=0 or abs(k[8]-1)>1e-5:raise ValueError('Invalid intrinsic')
        if any(abs(k[i])>1e-5 for i in (3,6,7)) or d['translation'][2]<=0:raise ValueError('Invalid camera')
        r=d['rotation']
        for i in range(3):
            for j in range(3):
                if abs(sum(r[3*i+c]*r[3*j+c] for c in range(3))-int(i==j))>.01:raise ValueError('Non-rigid rotation')
        det=r[0]*(r[4]*r[8]-r[5]*r[7])-r[1]*(r[3]*r[8]-r[5]*r[6])+r[2]*(r[3]*r[7]-r[4]*r[6])
        if abs(det-1)>.01:raise ValueError('Reflected rotation')
    return d
class Jobs:
    def __init__(self,folder,runner=None):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True);self.records={};self.lock=Lock();self.pool=ThreadPoolExecutor(max_workers=1);self.runner=runner or self.execute
        # Only this module's UUID-named transient files inside its own directory.
        for path in self.folder.iterdir():
            if path.is_file() and re.fullmatch(r'[0-9a-f]{32}\.(jpg|json)',path.name):path.unlink()
    def execute(self,path,key,out):
        python=ROOT/'.venv-gpu/Scripts/python.exe'
        if not python.exists():raise RuntimeError('Local GPU runtime unavailable')
        env=dict(os.environ,HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
        r=subprocess.run([str(python),'-X','utf8',str(ROOT/'research/photo_v38/worker.py'),'--image',str(path),'--model-key',key,'--output',str(out)],cwd=ROOT,env=env,capture_output=True,timeout=600,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if r.returncode or not out.exists():raise RuntimeError('Local alignment failed')
        return json.loads(out.read_text(encoding='utf-8'))
    def submit(self,data,key):
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}',key):raise HTTPException(422,'Invalid model key')
        source=ROOT/'unity/Assets/Yaneodo/Resources/Lego'/(key+'.json')
        if not source.is_file():raise HTTPException(422,'Unregistered model')
        asset=json.loads(source.read_text(encoding='utf-8'))
        if not asset.get('instruction_mapping_reviewed') or asset.get('model_key')!=key or asset.get('units')!='metres':raise HTTPException(422,'Unreviewed model')
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        with self.lock:
            self.records={k:v for k,v in self.records.items() if v['state'] in ('queued','running') or time.monotonic()-v['created']<1800}
            if sum(v['state'] in ('queued','running') for v in self.records.values())>=2:raise HTTPException(429,'Alignment queue full')
            token=uuid4().hex;self.records[token]=dict(id=token,state='queued',model_key=key,created=time.monotonic(),pose=None)
            path=self.folder/(token+'.jpg');path.write_bytes(data)
        self.pool.submit(self.work,token,path,key,digest);return self.get(token)
    def work(self,token,path,key,digest):
        out=self.folder/(token+'.json')
        with self.lock:self.records[token]['state']='running'
        try:
            pose=validate_pose(self.runner(path,key,out),key,digest)
            with self.lock:self.records[token].update(state='complete',pose=pose)
        except Exception:
            with self.lock:self.records[token].update(state='failed')
        finally:path.unlink(missing_ok=True);out.unlink(missing_ok=True)
    def get(self,token):
        with self.lock:
            if token not in self.records:raise HTTPException(404,'Alignment job not found')
            return {k:v for k,v in self.records[token].items() if k!='created'}
def router(settings,auth):
    route=APIRouter();jobs=Jobs(settings.data_dir/'photo-alignment-tmp')
    @route.post('/v1/photo-alignment',dependencies=auth,status_code=202)
    async def create(image:UploadFile=File(...),model_key:str=Form(...)):
        raw=await image.read(settings.max_upload_bytes+1)
        if len(raw)>settings.max_upload_bytes:raise HTTPException(413,'Image too large')
        data,_,_=normalize_image(raw,image.content_type,settings.max_image_pixels)
        return jobs.submit(data,model_key)
    @route.get('/v1/photo-alignment/{token}',dependencies=auth)
    def get(token:str):return jobs.get(token)
    return route
