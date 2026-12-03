"""CPU verification of fixed sources, actual checkpoint changes, splits and privacy."""
from pathlib import Path
import hashlib,json,os

HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parent;PROJECT=RESEARCH.parent


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    checks={};frozen=read(HERE/'frozen.json');data=read(HERE/'data-frozen.json');source=read(HERE/'source-lock.json');protocol=read(HERE/'protocol.json')
    for category,files in [('data',data['files']),('source',frozen['sources'])]:
        for n,d in files.items():checks[category+':'+n]=sha(HERE/n)==d
    checks['data_freeze']=sha(HERE/'data-frozen.json')==frozen['data_freeze_sha256']
    checks['source_unchanged_since_preparation']=source['source_hashes']==frozen['sources']==data['sources']
    checks['shared_proposals']=sha(RESEARCH/'proposals_v49/proposals49.py')==frozen['shared_proposal_sha256']==protocol['proposal_source_sha256']
    for n,k in [('model.pt','model_sha256'),('last-trained.pt','last_trained_sha256'),('development.json','development_sha256'),('development-rows.json','development_rows_sha256'),('training.json','training_sha256')]:checks[n]=sha(HERE/n)==frozen[k]
    checks['parent']=sha(RESEARCH/'proposals_v49_native/model.pt')==source['parent_sha256']==frozen['parent_sha256']==frozen['reference_sha256']
    checks['selection_before_training']=sha(RESEARCH/'target_v50_eval/selection-frozen.json')==frozen['evaluation_selection_sha256']==source['evaluation_selection_sha256']
    checks['source_rows']=sha(RESEARCH/'alignment_v24/source/real-records.json')==source['source_rows_sha256']
    for item in read(HERE/'cache-manifest.json'):checks['cache:'+item['path']]=sha(HERE/item['path'])==item['sha256']
    scenes={s['id']:s for s in read(HERE/'scenes.json')};rows=read(HERE/'rows.json');groups={}
    for s in scenes.values():
        for p,k in [('image','image_sha256'),('masks','masks_sha256')]:checks[p+':'+s['id']]=sha(HERE/s[p])==s[k]
        groups.setdefault(s['role'],set()).add(s['source_sequence'])
    checks['disjoint_roles']=not any(groups[a]&groups[b] for a,b in [('train','selection'),('train','calibration'),('selection','calibration')])
    checks['role_counts']={r:len(s) for r,s in groups.items()}==dict(train=100,selection=10,calibration=10)
    checks['requests_same_role']=all(r['role']==scenes[r['scene']]['role']==protocol['roles'][r['target']] for r in rows)
    checks['wrong_cad_single_object_originals']=all(scenes[r['scene']]['kind']=='real' and r['target']!=scenes[r['scene']]['source_sequence'] for r in rows if r['kind']=='wrong_cad')
    checks['bounded_proposals']=all(len(s['boxes'])<=60 and s['gt_used_for_proposals'] is False for s in scenes.values())
    checks['no_test_paths']=all('pixie' not in str(s).lower() for s in scenes.values())
    generic=read(HERE/'generic-source.json')
    checks['generic_loader']=sha(RESEARCH/'sources_v50/generic_data.py')==generic['loader_sha256']
    checks['generic_lock']=sha(RESEARCH/'sources_v50/data-lock.json')==generic['data_lock_sha256']
    checks['generic_train_only']=not generic['dev_images_used'] and len(generic['images'])==12 and all(n.split('/')[0] in ['000000','000001','000002'] for n in generic['images'])
    checks['generic_dev_not_in_model_dev']=all('YCB' not in s['augmentation'].get('background_source','') for s in scenes.values() if s['role']!='train')
    for p,d in read(HERE/'preserve.json').items():checks['app:'+p]=sha(PROJECT/p)==d
    import torch
    parent=torch.load(RESEARCH/'proposals_v49_native/model.pt',map_location='cpu',weights_only=True)['state'];model=torch.load(HERE/'model.pt',map_location='cpu',weights_only=True)['state'];training=read(HERE/'training.json')
    actual=[n for n,v in model.items() if not torch.equal(parent[n],v)]
    checks['checkpoint_changes_match_training_record']=actual==training['changed_cnn_tensors']
    checks['actual_layer4_changes']=any(n.startswith('backbone.encoder.layer4') for n in actual)
    checks['only_declared_query_layers_changed']=all(n.startswith(('backbone.encoder.layer4','backbone.spatial','backbone.projector')) for n in actual)
    checks['gradient_training']=training['nonzero_layer4_gradient'] and training['steps']>0 and training['epochs']==8
    patterns=[os.environ.get(k,'').casefold() for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];patterns=[p for p in patterns if len(p)>=2]
    patterns=set(patterns+[p.replace('\\','/') for p in patterns]);patterns.update(json.dumps(p,ensure_ascii=True)[1:-1] for p in tuple(patterns))
    files=[p for p in HERE.rglob('*') if p.suffix in ['.py','.json','.jsonl','.md','.txt','.log']]
    hits=[p.relative_to(HERE).as_posix() for p in files if any(s in p.read_text(encoding='utf-8',errors='replace').casefold() for s in patterns)]
    report=dict(checks=checks,all_passed=all(checks.values()),failed=[k for k,v in checks.items() if not v],personal_identifier_files=hits,actual_changed_cnn_tensors=actual,scanned_text_files=len(files),app_applied=False)
    (HERE/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8');assert report['all_passed'] and not hits
    print(json.dumps(dict(checks=len(checks),all_passed=True,actual_changed_cnn_tensors=len(actual),personal_identifier_matches=len(hits))))


if __name__=='__main__':main()
