import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *
from followup import Head,evaluate2,ARMS2
from network import calibrated
from train import Cache,iou
from verify import privacy
import subprocess

def main():
    setup();out=ROOT/'results/followup';start=read(out/'started.json');assert sha(ROOT/'followup.py')==start['source_sha256'];assert sha(ROOT/'followup-protocol.json')==start['protocol_sha256'];rows=read(ROOT/'cache/records.json');by={r['path']:i for i,r in enumerate(rows)};c=Cache();x=torch.load(ROOT/'cache/conditioned.pt',weights_only=True);valid=c.t['valid'][:,1];alignment=read(R/'pose_v6/results/lego/alignments.json');counts={'models':0,'scores':0,'positive_masks':0,'cli':0};seen=set()
    for arm in ARMS2:
        saved=read(out/f'{arm}-predictions.json')
        for held in sorted({r['category'] for r in saved}):
            b=torch.load(out/f'{arm}-{held}.pt',weights_only=True);assert b['max_weight_delta']>0;assert all(rows[by[p]]['category'] not in [held,b['development']] for p in b['seen_training_paths']);assert arm=='conditioned_plus_sim' or all(rows[by[p]]['domain']=='real' for p in b['seen_training_paths']);seen.update(p for p in b['seen_training_paths'] if rows[by[p]]['domain']=='synthetic');hist=read(out/f'{arm}-{held}-history.json');best=max(hist,key=lambda r:(r['objective'],r['development']['f2'],-r['development']['false_positive_rate']));assert best['epoch']==b['epoch'];m=Head().cuda();m.load_state_dict(b['state']);rs=[r for r in saved if r['category']==held];ids=[by[r['path']] for r in rs];ci=[i for i,r in enumerate(rows) if r['category']==held and r['role']=='calibration'];raw,maps=evaluate2(m,x,valid,ids);support,_=evaluate2(m,x,valid,ci);scores,_,_=calibrated(raw,support)
            for i,r,s,p in zip(ids,rs,scores,maps):
                assert abs(float(s)-r['score'])<1e-6;assert r['raw_error']==bool(s>b['threshold']) and r['can_advance'] is False;counts['scores']+=1
                if r['label']:assert abs(iou(c,i,p)-r['iou'])<1e-7;counts['positive_masks']+=1
            counts['models']+=1
        cases=[next(i for i,r in enumerate(rows) if r['domain']=='real' and r['category']=='Pig' and r['role']=='test' and r['label']),next(i for i,r in enumerate(rows) if r['domain']=='real' and r['role']=='test' and not r['label']),next(i for i,r in enumerate(rows) if r['domain']=='real' and r['role']=='test' and not alignment[i]['success'])]
        for i in cases:
            r=rows[i];cmd=[sys.executable,str(ROOT/'predict_followup.py'),str(R/r['path']),'--checkpoint',str(out/f"{arm}-{r['category']}.pt"),'--normalization',str(out/'feature-normalization.json'),'--support',str(out/f'{arm}-normal-support.json')]
            for p in dict.fromkeys([alignment[i]['reference']]+alignment[i]['candidate_references']):cmd+=['--reference',str(R/p)]
            proc=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8');assert proc.returncode==0,'Followup CLI failed';o=json.loads(proc.stdout);s=next(s for s in saved if s['path']==r['path']);assert abs(o['raw_map_score']-s['raw_map_score'])<.003;assert abs(o['normal_standardized_score']-s['score'])<.01;assert o['can_advance'] is False and o['requires_retake']==(not alignment[i]['success']);assert alignment[i]['success'] or o['missing_candidate'] is None;counts['cli']+=1
    paths=list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+[p for p in out.rglob('*') if p.is_file()];report={'passed':True,**counts,'backbone_frozen':True,'spatial_CNN_trainable_parameters':sum(p.numel() for p in Head().parameters()),'synthetic_unique_seen_selected_checkpoints':len(seen),'privacy':privacy(paths)};dump(ROOT/'results/followup-verification.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
