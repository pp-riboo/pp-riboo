"""No-gradient, development-selected normal-support threshold followup."""
from common import *
from network import foundation,Lego
from train import evaluate_lego,ARMS
from decision import metrics,aggregate
import time

def main():
    setup();start=time.monotonic();out=ROOT/'results/calibration';out.mkdir(exist_ok=True)
    if (out/'selection.json').exists():raise RuntimeError('Existing calibration preserved')
    dump(out/'started.json',{'protocol_sha256':sha(ROOT/'calibration-protocol.json'),'source_sha256':sha(Path(__file__)),'after_initial_test_inspection':True})
    c=torch.load(ROOT/'cache/lego.pt',weights_only=True);rows=read(ROOT/'cache/lego-records.json');base=foundation();cats=sorted({r['category'] for r in rows});selections={}
    for arm in ARMS:
        selections[arm]={}
        for held in cats:
            b=torch.load(ROOT/'results/lego'/f'{arm}-{held}.pt',weights_only=True);m=Lego(base,arm=='tuned_last_block').cuda();m.load_state_dict(b['state']);dev=b['development']
            ci={cat:[i for i,r in enumerate(rows) if r['category']==cat and r['role']=='calibration'] for cat in [held,dev]};assert all(len(ids)==10 for ids in ci.values())
            vi=[i for i,r in enumerate(rows) if r['category']==dev and r['role']=='test'];vy=[rows[i]['label'] for i in vi];vs,_=evaluate_lego(m,c,vi);supports={cat:evaluate_lego(m,c,ids)[0] for cat,ids in ci.items()};candidates=[]
            for option in ['original_development_threshold',.5,.7,.8,.9,.95,1.,'abstain_threshold_1']:
                dt=b['threshold'] if option=='original_development_threshold' else 1. if option=='abstain_threshold_1' else float(torch.quantile(supports[dev],option))
                ht=b['threshold'] if option=='original_development_threshold' else 1. if option=='abstain_threshold_1' else float(torch.quantile(supports[held],option))
                met=metrics(vy,vs,dt);candidates.append({'option':option,'development':met,'held_threshold':ht})
            valid=[r for r in candidates if r['development']['false_positive_rate']<=.2+1e-8]
            choice=max(valid,key=lambda r:(r['development']['f2'],-r['development']['false_positive_rate'],r['option']=='original_development_threshold',r['development']['threshold']))
            selections[arm][held]={'choice':choice,'candidates':candidates,'calibration_scores':{k:v.tolist() for k,v in supports.items()},'calibration_paths':{k:[rows[i]['path'] for i in ix] for k,ix in ci.items()},'checkpoint_sha256':sha(ROOT/'results/lego'/f'{arm}-{held}.pt')}
            del m;torch.cuda.empty_cache()
    dump(out/'selection.json',selections)
    results={}
    for arm in ARMS:
        predictions=read(ROOT/'results/lego'/f'{arm}-predictions.json')
        for r in predictions:
            r['original_threshold']=r['threshold'];r['threshold']=selections[arm][r['category']]['choice']['held_threshold'];r['raw_error']=r['score']>r['threshold'];r['normal_support_required']=10
        m=aggregate(predictions);m['by_category']={cat:aggregate([r for r in predictions if r['category']==cat]) for cat in cats};m['accepted_registration']=aggregate([r for r in predictions if r['registration_success']]);results[arm]=m;dump(out/f'{arm}-predictions.json',predictions)
    results['seconds']=round(time.monotonic()-start,2);results['exploratory_after_initial_test_inspection']=True;dump(out/'metrics.json',results)
    print('CALIBRATION',json.dumps({arm:{k:v for k,v in results[arm].items() if k!='by_category'} for arm in ARMS}),flush=True)

if __name__=='__main__':main()
