"""CPU-only provenance, fair-comparison, source, app, and identifier checks."""
from pathlib import Path
import ast
import hashlib
import json
import os

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parent
PROJECT=RESEARCH.parent
ORIGINAL=RESEARCH/'proposals_v49'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def function(path,name):
    return next(n for n in ast.parse(path.read_text(encoding='utf-8')).body
                if isinstance(n,ast.FunctionDef) and n.name==name)


def main():
    frozen=read(HERE/'frozen.json');cnn=read(HERE/'cnn-frozen.json')
    manifest=read(HERE/'context-manifest.json');copied=read(HERE/'copied-sources.json')
    protocol=read(HERE/'cnn-protocol.json');old_protocol=read(ORIGINAL/'cnn-protocol.json')
    checks={}
    def check(name,value):checks[name]=bool(value)
    for name,digest in copied['original_sources'].items():check('original_source:'+name,sha(ORIGINAL/name)==digest)
    check('original_freeze_unchanged',sha(ORIGINAL/'frozen.json')==copied['original_frozen_sha256'])
    check('original_freeze_in_final',sha(ORIGINAL/'frozen.json')==frozen['original_v49_freeze_sha256'])
    for name,digest in cnn['sources'].items():check('cnn_source:'+name,sha(HERE/name)==digest)
    for name,digest in frozen['sources'].items():check('runtime_source:'+name,sha(HERE/name)==digest)
    for name,digest in manifest['sources'].items():check('cache_source:'+name,sha(HERE/name)==digest)
    check('context_cache',sha(HERE/'context-data.pt')==manifest['cache_sha256'])
    check('manifest_freeze',sha(HERE/'context-manifest.json')==cnn['manifest_sha256'])
    check('cnn_protocol',sha(HERE/'cnn-protocol.json')==cnn['protocol_sha256'])
    check('selected_model',sha(HERE/'model.pt')==cnn['model_sha256'])
    check('last_trained_model',sha(HERE/'last-trained.pt')==cnn['last_trained_sha256'])
    check('same_v47_parent',sha(RESEARCH/'parts_v47_train/model.pt')==cnn['parent_sha256']==old_protocol['parent_sha256'])
    check('cnn_freeze_in_final',sha(HERE/'cnn-frozen.json')==frozen['cnn_freeze_sha256'])
    check('development',sha(HERE/'development.json')==frozen['development_sha256'])
    check('development_rows',sha(HERE/'development-rows.json')==frozen['development_rows_sha256'])
    check('development_protocol',sha(HERE/'development-protocol.json')==frozen['protocol_sha256'])
    check('evaluation_selection',sha(RESEARCH/'proposals_v49_eval/selection-frozen.json')==frozen['evaluation_selection_sha256'])
    check('shared_proposal_source',sha(RESEARCH/frozen['shared_proposal_path'])==frozen['shared_proposal_sha256']==copied['shared_proposal_sha256'])
    check('sam_weights',sha(RESEARCH/'alignment_v22/weights/sam_vit_b_01ec64.pth')==frozen['sam_weights_sha256'])
    check('no_duplicate_sam_cache',not (HERE/'sam-cache').exists())
    for key in ['seed','epochs','parent_sha256','train_real','selection_real','calibration_real','part_train_images','objective','BN_frozen','trainable_parameters']:
        check('same_training_setting:'+key,protocol[key]==old_protocol[key])
    check('matched_training_resolution',manifest['input_long_edge']==protocol['input_long_edge']==640
          and manifest['source_to_runtime_resolution_matched'] is True
          and protocol['source_to_runtime_resolution_matched'] is True)
    check('crop_formula_unchanged',ast.dump(function(HERE/'common49.py','context_crop'))==ast.dump(function(ORIGINAL/'common49.py','context_crop')))
    loops=[]
    for root in [HERE,ORIGINAL]:
        main_function=function(root/'train_cnn.py','main')
        loops.append(next(n for n in main_function.body if isinstance(n,ast.For) and ast.unparse(n.target)=='epoch'))
    check('epoch_loop_unchanged',ast.dump(loops[0])==ast.dump(loops[1]))
    source=read(RESEARCH/'alignment_v24/source/real-records.json')
    check('source_sha',sha(RESEARCH/'alignment_v24/source/real-records.json')==manifest['source_sha256'])
    check('assembly_source_alignment',manifest['source_sha256']==read(RESEARCH/'vision_v46/data-manifest.json')['source_rows_sha256'])
    check('source_row_order',len(source)==len(manifest['rows'])==3909 and all(a['sequence']==b['sequence'] for a,b in zip(source,manifest['rows'])))
    for name,digest in read(HERE/'preserve.json').items():check('app:'+name,sha(PROJECT/name)==digest)
    values=[os.environ.get(key,'').casefold() for key in ['USERPROFILE','USERNAME','COMPUTERNAME']]
    values=[v for v in values if len(v)>=2]
    variants=set(values+[v.replace('\\','/') for v in values]);variants.update(json.dumps(v,ensure_ascii=True)[1:-1] for v in tuple(variants))
    files=[p for p in HERE.rglob('*') if p.is_file() and p.suffix in ['.py','.json','.md','.txt','.log']]
    hits=[p.relative_to(HERE).as_posix() for p in files if any(v in p.read_text(encoding='utf-8',errors='replace').casefold() for v in variants)]
    output=dict(checks=checks,all_checks_passed=all(checks.values()),user_identifier_files=hits,
                scanned_text_files=len(files),test_answers_read_by_verifier=False,
                parent_source_files_unchanged=all(v for k,v in checks.items() if k.startswith('original_source:')))
    (HERE/'verification.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    assert output['all_checks_passed'] and not hits,output
    print(json.dumps(dict(checks=len(checks),all_passed=True,user_identifier_matches=len(hits))))


if __name__=='__main__':main()
