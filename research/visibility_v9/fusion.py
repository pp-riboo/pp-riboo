"""Development-guarded use of the CNN signal; retain v8 localization and retake gate."""
from common import *
from network import Comparator,infer
from decision import DecisionHead,metrics,aggregate

def combine(old,new,old_threshold,new_threshold,alpha,both_aligned):
    old=torch.as_tensor(old).float();new=torch.as_tensor(new).float()
    logit=lambda v:torch.logit(torch.as_tensor(v).float().clamp(1e-6,1-1e-6))
    base=logit(old)-logit(old_threshold);extra=logit(new)-logit(new_threshold);weight=torch.as_tensor(both_aligned).float()*alpha
    return ((1-weight)*base+weight*extra).sigmoid()

def main():
    setup();out=ROOT/'results/lego';prior=R/'recall_v8/results/lego';target=out/'fusion.json'
    if target.exists():raise RuntimeError('Existing fusion results preserved')
    v8folds=read(prior/'folds.json');v9folds=[f for f in read(out/'folds.json') if f['arm']=='finetuned_layer3'];records=read(out/'records.json');lookup={r['path']:i for i,r in enumerate(records)};oldalign={r['path']:r['success'] for r in read(prior/'alignments.json')};newalign={r['path']:r['success'] for r in read(out/'alignments.json')};cache=torch.load(ROOT/'cache/early.pt',weights_only=True);selections=[]
    for f in v9folds:
        cat=f['held_out'];bundle=torch.load(prior/f'image-{cat}.pt',weights_only=True);audit=torch.load(prior/f'audit-{cat}.pt',weights_only=True);network=DecisionHead(bundle['kind']).cuda().eval();network.load_state_dict(bundle['state']);x=((audit['development_features']-bundle['training_center'])/bundle['training_scale']).clamp(-6,6).cuda()
        with torch.inference_mode():oldscores=network(x).sigmoid().cpu()
        ids=torch.tensor([lookup[p] for p in f['development_paths']]);model=Comparator(finetune=False).cuda().eval();model.load_state_dict(torch.load(out/f'finetuned_layer3-{cat}.pt',weights_only=True)['state']);newscores,_=infer(model,cache,ids);both=torch.tensor([oldalign[p] and newalign[p] for p in f['development_paths']]);y=audit['development_labels']
        base=metrics(y,combine(oldscores,newscores,bundle['threshold'],f['threshold'],0,both),.5);best=base;alpha=0.;trials=[]
        for candidate in [0.,.25,.5]:
            m=metrics(y,combine(oldscores,newscores,bundle['threshold'],f['threshold'],candidate,both),.5);trials.append({'alpha':candidate,'metrics':m})
            if m['false_alarms']<=base['false_alarms'] and m['f2']>best['f2']+1e-12:best=m;alpha=candidate
        selections.append({'held_out':cat,'alpha':alpha,'v8_threshold':bundle['threshold'],'v9_threshold':f['threshold'],'development_paths':f['development_paths'],'baseline_development':base,'selected_development':best,'trials':trials})
    dump(out/'fusion-selection.json',{'protocol_sha256':sha(ROOT/'fusion-protocol.json'),'source_sha256':sha(Path(__file__)),'selections':selections,'all_folds_locked_before_fused_held_evaluation':True})
    d=read(out/'comparison.json');old={r['path']:r for r in d['v8_rows']};selection={s['held_out']:s for s in selections};rows=[]
    for r in d['rows']['finetuned_layer3']:
        a=old[r['path']];s=selection[r['category']];value=float(combine(a['score'],r['score'],s['v8_threshold'],s['v9_threshold'],s['alpha'],a['alignment_success'] and r['alignment_success']))
        rows.append({**a,'score':value,'raw_error':value>.5,'threshold':.5,'alpha':s['alpha'],'v9_alignment_success':r['alignment_success'],'v9_references':r['references']})
    report={'full_raw':aggregate(rows),'v8_aligned_subset_raw':aggregate([r for r in rows if r['alignment_success']]),'rows':rows,'selections':selections,'v8_localization_retained':True,'selection_sha256':sha(out/'fusion-selection.json'),'evaluation_reused':True,'followup_after_standalone_test_inspection':True,'can_advance':False};dump(target,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['rows','selections']},indent=2));print('selected alphas',[(s['held_out'],s['alpha']) for s in selections],flush=True)
if __name__=='__main__':main()
