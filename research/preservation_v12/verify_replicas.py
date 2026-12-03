import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *
from network import Head,calibrated
from train import iou,select_threshold
from train_cycle import CycleCache,evaluate
from verify import privacy
import subprocess
def main():
    setup();out=ROOT/'results/replicas';started=read(out/'started.json');assert started['source_sha256']==sha(ROOT/'replicate.py');assert started['protocol_sha256']==sha(ROOT/'replica-protocol.json');c=CycleCache();rows=read(ROOT/'cache/records.json');by={r['path']:i for i,r in enumerate(rows)};old=read(R/'pose_v6/results/lego/alignments.json');count={'models':0,'scores':0,'positive_masks':0,'cli':0}
    for seed in [20261129,20261130]:
        b=torch.load(out/f'{seed}.pt',weights_only=True);assert b['max_weight_delta']>0;assert all(rows[by[p]]['category'] not in ['Pig','Scorpion'] for p in b['seen_training_paths']);hist=read(out/f'{seed}-history.json');best=max(hist,key=lambda r:(r['objective'],-r['development']['false_positive_rate'],r['development']['f1']));assert best['epoch']==b['epoch'];m=Head().cuda();m.load_state_dict(b['state']);vi=[i for i,r in enumerate(rows) if r['category']=='Scorpion' and r['role']=='test'];ci=[i for i,r in enumerate(rows) if r['category']=='Scorpion' and r['role']=='calibration'];rs,_=evaluate(m,c,vi,b['arm']);support,_=evaluate(m,c,ci,b['arm']);scores,_,_=calibrated(rs,support);assert abs(select_threshold([rows[i]['label'] for i in vi],scores)['threshold']-b['threshold'])<1e-6
        saved=read(out/f'{seed}-predictions.json');ids=[by[r['path']] for r in saved];ci=[i for i,r in enumerate(rows) if r['category']=='Pig' and r['role']=='calibration'];raw,maps=evaluate(m,c,ids,b['arm']);support,_=evaluate(m,c,ci,b['arm']);scores,_,_=calibrated(raw,support)
        for i,r,s,p in zip(ids,saved,scores,maps):
            assert abs(r['score']-float(s))<1e-6 and r['raw_error']==bool(s>b['threshold']);count['scores']+=1
            if r['label']:assert abs(r['iou']-iou(c,i,p))<1e-7;count['positive_masks']+=1
        i=next(i for i in ids if rows[i]['label']);cmd=[sys.executable,str(ROOT/'predict_cycle.py'),str(R/rows[i]['path']),'--reference',str(R/old[i]['reference']),'--checkpoint',str(out/f'{seed}.pt'),'--normalization',str(ROOT/'results/cycle-normalization.json'),'--support',str(out/f'{seed}-normal-support.json')];p=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8');assert p.returncode==0;value=json.loads(p.stdout);assert value['can_advance'] is False;assert abs(value['normal_standardized_score']-next(r['score'] for r in saved if r['path']==rows[i]['path']))<.01;count['cli']+=1;count['models']+=1
    paths=list(out.glob('*'))+[ROOT/'replicate.py',ROOT/'replica-protocol.json'];result={'passed':True,**count,'initialization_only_sampling_plans_unchanged':True,'privacy':privacy([p for p in paths if p.is_file()])};dump(ROOT/'results/replica-verification.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
