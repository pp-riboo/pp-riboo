"""Generated manual cases sent as images to the actual localhost model API."""
from pathlib import Path
import json,httpx,sys
sys.excepthook=lambda t,v,b:print('API verification failed:',t.__name__)
root=Path(__file__).resolve().parents[2];area=Path(__file__).resolve().parent
rows=[json.loads(x) for x in (area/'manual-test/records.jsonl').read_text().splitlines()];results=[]
with httpx.Client(base_url='http://127.0.0.1:8028',timeout=90) as client:
    models=client.get('/v1/research/models');assert models.status_code==200
    assert any(m['id']=='lego-local-v28-experimental' for m in models.json()['items'])
    for row in rows:
        response=client.post('/v1/research/assembly-errors',data={'model_id':'lego-local-v28-experimental','declared_domain':'lego_local_v28','expected_state_id':'OMR21340-manual-book2'},files={'image':('input.png',(area/'manual-test'/row['image']).read_bytes(),'image/png')})
        assert response.status_code==200
        p=response.json();assert p['source']=='model' and not p['can_advance'] and not p['correction_ready'] and p['preview_model_key']=='candidate-21340'
        results.append({'image':row['image'],'generated_label':row['label'],'prediction':p})
report={'source':'synthetic_omr_manual_test','actual_localhost_api':True,'physical_camera':False,'normal_approval':False,
        'normal':sum(r['generated_label']==0 for r in results),'missing':sum(r['generated_label']==1 for r in results),
        'hits':sum(r['generated_label']==1 and r['prediction']['decision']=='suspected_error' for r in results),
        'false_alarms':sum(r['generated_label']==0 and r['prediction']['decision']=='suspected_error' for r in results),'rows':results}
(area/'results/manual-api-test.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='rows'}))
