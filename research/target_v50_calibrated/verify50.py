"""CPU hash audit, same-trajectory proof, checkpoint and privacy verification."""
from pathlib import Path
import hashlib,json,os
HERE=Path(__file__).resolve().parent;DATA=HERE.parent/'target_v50';RESEARCH=HERE.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    checks={};f=read(HERE/'frozen.json');protocol=read(HERE/'protocol.json');sl=read(HERE/'source-lock.json');dl=read(DATA/'data-frozen.json');old=read(DATA/'frozen.json')
    checks['original_preserved']=sha(DATA/'frozen.json')==f['original_freeze_sha256']==sl['original_freeze_sha256']=='50ac92ffd6cafd12c1387d69bcb7ebed86f8914301ca7679c2224074758772b5'
    checks['data_freeze']=sha(DATA/'data-frozen.json')==f['data_freeze_sha256']==sl['data_freeze_sha256']==protocol['data_freeze_sha256']
    checks['protocol']=sha(HERE/'protocol.json')==f['protocol_sha256']==sl['protocol_sha256'];checks['source_lock']=sha(HERE/'source-lock.json')==f['source_lock_sha256']
    checks['source_snapshot']=sl['sources']==f['sources']
    for n,d in f['sources'].items():checks['new_source:'+n]=sha(HERE/n)==d
    for kind,files in [('data_file',dl['files']),('data_source',dl['sources'])]:
        for n,d in files.items():checks[kind+':'+n]=sha(DATA/n)==d
    for n,k in [('model.pt','model_sha256'),('last-trained.pt','last_trained_sha256'),('development.json','development_sha256'),('development-rows.json','development_rows_sha256'),('training.json','training_sha256')]:checks[n]=sha(HERE/n)==f[k]
    checks['same_parent']=sha(RESEARCH/'proposals_v49_native/model.pt')==f['parent_sha256']==f['reference_sha256']==old['parent_sha256']
    checks['selection_before_test']=sha(RESEARCH/'target_v50_eval/selection-frozen.json')==f['evaluation_selection_sha256']==old['evaluation_selection_sha256']
    for k in ['seed','training_seed','epochs','optimizer','objective','train_max_candidates','selected_source_indices','roles']:
        checks['same_training:'+k]=protocol[k]==read(DATA/'protocol.json')[k]
    for p,d in read(HERE/'preserve.json').items():checks['app:'+p]=sha(RESEARCH.parent/p)==d
    import torch
    def checkpoint(p):return torch.load(p,map_location='cpu',weights_only=True)
    parent=checkpoint(RESEARCH/'proposals_v49_native/model.pt')['state'];new=checkpoint(HERE/'model.pt');training=read(HERE/'training.json')
    changed=[n for n,v in new['state'].items() if not torch.equal(parent[n],v)];checks['actual_cnn_changes']=changed==training['changed_cnn_tensors'] and any(n.startswith('backbone.encoder.layer4') for n in changed)
    checks['only_declared_cnn_layers']=all(n.startswith(('backbone.encoder.layer4','backbone.spatial','backbone.projector')) for n in changed)
    trajectory={}
    for epoch,previous in [(1,DATA/'model.pt'),(8,DATA/'last-trained.pt')]:
        a=checkpoint(previous);b=checkpoint(HERE/'epochs'/f'epoch-{epoch}.pt')
        for branch in ['state','head']:
            diffs=[float((a[branch][n].float()-v.float()).abs().max()) for n,v in b[branch].items()]
            trajectory[f'epoch{epoch}_{branch}']=dict(exact_equal=all(torch.equal(a[branch][n],v) for n,v in b[branch].items()),max_abs_difference=max(diffs))
    checks['all_epoch_weights_saved']=all((HERE/'epochs'/f'epoch-{i}.pt').is_file() for i in range(1,9))
    # Numeric drift would be reported rather than being hidden by forcing equality.
    patterns=[os.environ.get(k,'').casefold() for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];patterns=[p for p in patterns if len(p)>=2];patterns=set(patterns+[p.replace('\\','/') for p in patterns]);patterns.update(json.dumps(p,ensure_ascii=True)[1:-1] for p in tuple(patterns))
    files=[p for p in HERE.rglob('*') if p.suffix in ['.py','.json','.jsonl','.md','.txt','.log']];hits=[p.relative_to(HERE).as_posix() for p in files if any(s in p.read_text(encoding='utf-8',errors='replace').casefold() for s in patterns)]
    result=dict(checks=checks,all_passed=all(checks.values()),failed=[k for k,v in checks.items() if not v],same_trajectory=trajectory,all_checked_trajectory_tensors_exact=all(v['exact_equal'] for v in trajectory.values()),actual_cnn_changes=changed,personal_identifier_files=hits,app_applied=False)
    (HERE/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');assert result['all_passed'] and not hits
    print(json.dumps(dict(checks=len(checks),all_passed=True,actual_cnn_tensors=len(changed),trajectory_exact=result['all_checked_trajectory_tensors_exact'],personal_identifier_matches=len(hits))))


if __name__=='__main__':main()
