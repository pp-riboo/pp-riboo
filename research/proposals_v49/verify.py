"""CPU hashes/splits/privacy audit of both preserved v49 attempts."""
from pathlib import Path
import hashlib,json,os
ROOT=Path(__file__).resolve().parent
RESEARCH=ROOT.parent
PROJECT=RESEARCH.parent


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    checks={};source=read(RESEARCH/'alignment_v24/source/real-records.json')
    original=read(RESEARCH/'vision_v46/data-manifest.json')
    checks['shared_source_order']=sha(RESEARCH/'alignment_v24/source/real-records.json')==original['source_rows_sha256']
    for name in ['proposals_v49','proposals_v49_native']:
        folder=RESEARCH/name;lock=read(folder/'frozen.json');cnn=read(folder/'cnn-frozen.json');manifest=read(folder/'context-manifest.json')
        expected={folder/'cnn-frozen.json':lock['cnn_freeze_sha256'],folder/'model.pt':cnn['model_sha256'],
            folder/'last-trained.pt':cnn['last_trained_sha256'],folder/'cnn-protocol.json':cnn['protocol_sha256'],
            folder/'context-manifest.json':cnn['manifest_sha256'],folder/'context-data.pt':manifest['cache_sha256'],
            folder/'development.json':lock['development_sha256'],folder/'development-rows.json':lock['development_rows_sha256'],
            folder/'development-protocol.json':lock['protocol_sha256'],
            RESEARCH/'parts_v47_train/model.pt':cnn['parent_sha256'],
            RESEARCH/'proposals_v49_eval/selection-frozen.json':lock['evaluation_selection_sha256'],
            RESEARCH/'alignment_v22/weights/sam_vit_b_01ec64.pth':lock['sam_weights_sha256']}
        for p,digest in expected.items():checks[name+':'+p.relative_to(RESEARCH).as_posix()]=sha(p)==digest
        if 'shared_proposal_path' in lock:
            shared=(RESEARCH/lock['shared_proposal_path']).resolve();assert shared.is_relative_to(RESEARCH)
            checks[name+':shared_proposal']=sha(shared)==lock['shared_proposal_sha256']
            checks[name+':original_freeze']=sha(ROOT/'frozen.json')==lock['original_v49_freeze_sha256']
        for origin,entry in [('cnn',cnn),('pipeline',lock),('cache',manifest)]:
            for file,digest in entry['sources'].items():
                path=(folder/file).resolve();assert path.is_relative_to(RESEARCH)
                checks[name+':'+origin+':'+file]=sha(path)==digest
        rows=manifest['rows'];checks[name+':row_order']=len(rows)==len(source) and all(a['source']==b['path'] and a['sequence']==b['sequence'] for a,b in zip(rows,source))
        group={}
        for row in rows:group.setdefault(row['role'],set()).add(row['sequence'])
        checks[name+':object_counts']={k:len(v) for k,v in group.items()}==dict(train=100,selection=10,calibration=10)
        checks[name+':disjoint_objects']=not(group['train']&group['selection'] or group['train']&group['calibration'] or group['selection']&group['calibration'])
        checks[name+':native_source_paths']=all((RESEARCH/r['source']).resolve().is_relative_to(RESEARCH) and 'pixie' not in r['source'].lower() for r in rows)
        for path,digest in read(folder/'preserve.json').items():checks[name+':app:'+path]=sha(PROJECT/path)==digest
        checks[name+':actual_training']=len(read(folder/'cnn-training.json')['changed_tensors'])>0
    selected=read(ROOT/'selected.json')
    for name,record in selected['attempts'].items():checks['selected:'+name]=sha(RESEARCH/name/'frozen.json')==record['freeze_sha256']
    values=[os.environ.get(k,'').casefold() for k in ['USERPROFILE','USERNAME','COMPUTERNAME']]
    values=[v for v in values if len(v)>=2]
    patterns=set(values+[v.replace('\\','/') for v in values])
    patterns.update(json.dumps(v,ensure_ascii=True)[1:-1] for v in tuple(patterns))
    files=[]
    for folder in [ROOT,RESEARCH/'proposals_v49_native',RESEARCH/'proposals_v49_eval',RESEARCH/'sources_v49']:
        files.extend(p for p in folder.rglob('*') if p.is_file() and p.suffix in ['.json','.jsonl','.py','.md','.txt','.log'])
    files.extend([PROJECT/'docs/proposals-v49.md',PROJECT/'README.md'])
    hits=[p.relative_to(PROJECT).as_posix() for p in files if p.exists() and any(v in p.read_text(encoding='utf-8',errors='replace').casefold() for v in patterns)]
    report=dict(all_checks_passed=all(checks.values()),checks=checks,failed=[k for k,v in checks.items() if not v],
                scanned_text_files=len(files),user_identifier_files=hits,app_applied=False)
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    assert report['all_checks_passed'] and not hits
    print(json.dumps(dict(checks=len(checks),all_passed=True,privacy_matches=len(hits))))


if __name__=='__main__':main()
