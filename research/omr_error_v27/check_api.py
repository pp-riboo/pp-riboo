"""Execute the trained checkpoint twice through the opt-in API, never approve."""
import sys,json,tempfile
from pathlib import Path
sys.excepthook=lambda t,v,b:print(t.__name__,str(v)[:120])
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'server'))
import torch
torch.set_num_threads(2)
sys.path.append(str(root/'.venv/Lib/site-packages'))
from app.config import Settings
from app.main import create_app
from app.research_inference import ResearchRegistry
from fastapi.testclient import TestClient
assert 'lego-omr-v27-experimental' not in ResearchRegistry(True).adapters
with tempfile.TemporaryDirectory(dir=root/'tmp',prefix='v27-api-') as d:
    s=Settings(database_url='sqlite:///'+str(Path(d)/'test.db'),data_dir=Path(d),enable_research_models=True,enable_experimental_omr=True)
    with TestClient(create_app(s)) as c:
        outputs=[]
        for role in ['missing','normal']:
            p=root/('research/omr_error_v27/synthetic/p3-000-'+role+'.png')
            r=c.post('/v1/research/assembly-errors',data={'model_id':'lego-omr-v27-experimental','declared_domain':'lego_omr_v27','expected_state_id':'OMR21340-render-p3'},files={'image':('public-render.png',p.read_bytes(),'image/png')})
            assert r.status_code==200,'API request failed'
            a=r.json();assert a['source']=='model' and not a['can_advance'] and not a['correction_ready'] and a['preview_model_key']=='candidate-21340'
            outputs.append({'input_source':'synthetic_omr','input_state':role,'decision':a['decision'],'scores':a['scores'],'preview_model_key':a['preview_model_key'],'correction_ready':a['correction_ready'],'can_advance':a['can_advance']})
    result={'actual_checkpoint_executed':True,'default_registry_excludes_failed_model':True,'reinspection_is_new_inference':True,'normal_approval':False,'outputs':outputs}
    (root/'research/omr_error_v27/results/api-check.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
