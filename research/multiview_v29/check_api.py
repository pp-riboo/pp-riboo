"""Public real and deterministic rendered inputs, actual localhost inference, no truth sent."""
import json,sys,time,httpx
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];AREA=Path(__file__).resolve().parent
sys.excepthook=lambda t,v,b:print('v29 API check failed:',t.__name__)
rows=json.loads((AREA/'emulator-inputs.json').read_text());results=[]
with httpx.Client(base_url='http://127.0.0.1:8029',timeout=120) as client:
    for row in rows:
        p=ROOT/'unity/Assets/StreamingAssets/EmulatorV29'/row['image'];start=time.monotonic()
        response=client.post('/v1/research/assembly-errors',data=dict(model_id='lego-multiview-v29-experimental',declared_domain='lego_multiview_v29',expected_state_id=row['category']),files={'image':('capture.png',p.read_bytes(),'image/png')})
        assert response.status_code==200,response.status_code
        value=response.json();assert value['source']=='model' and not value['can_advance'] and not value['correction_ready'];assert value['model_id']=='lego-multiview-v29-experimental'
        results.append(dict(image=row['image'],source=row['source'],label=row['label'],prediction=value,seconds=round(time.monotonic()-start,3)))
        print(row['image'],value['decision'],flush=True)
report=dict(actual_localhost_inference=True,fixtures=False,camera=False,rows=results,by_source={s:dict(normal=sum(r['label']==0 for r in results if r['source']==s),missing=sum(r['label']==1 for r in results if r['source']==s),hits=sum(r['label']==1 and r['prediction']['decision']=='suspected_error' for r in results if r['source']==s),false_alarms=sum(r['label']==0 and r['prediction']['decision']=='suspected_error' for r in results if r['source']==s)) for s in {r['source'] for r in results}})
(AREA/'results/api-check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report['by_source']))
