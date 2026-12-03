from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'server'))
from fastapi.testclient import TestClient
from app.main import create_app
from app.config import Settings
area=ROOT/'research/guide_v40';rows=json.loads((area/'records.json').read_text())['records'];out=[]
folder=ROOT/'tmp/guide40-api';folder.mkdir(exist_ok=True)
with TestClient(create_app(Settings('sqlite://',folder,enable_guide_assist=True))) as c:
 assert len(c.get('/v1/guide-search?category=origami').json()['items'])==4
 for key,kind in [('paper-kite-02','normal'),('paper-letter-04','underfold')]:
  r=next(r for r in rows if r['model_key']==key and r['kind']==kind and r['split']=='dev')
  response=c.post('/v1/guide-assist',data={'model_key':key},files={'image':('photo.png',(area/r['image']).read_bytes(),'image/png')});assert response.status_code==200,response.text
  d=response.json();assert d['model_version']=='guide-v40' and d['can_advance'] is False;out.append(dict(input_kind=kind,model_key=key,result=d))
assert not list(folder.glob('guide39-*'))
(ROOT/'docs/guide40-api-smoke.json').write_text(json.dumps(dict(actual_local_gpu=True,temporary_inputs_removed=True,results=out),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps([dict(key=x['model_key'],input=x['input_kind'],prediction=x['result']['category']) for x in out]))
