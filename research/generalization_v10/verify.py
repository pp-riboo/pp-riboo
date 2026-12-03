"""Replay scores, thresholds and masks; audit exclusion and actual vision-block updates."""
from common import *
from network import foundation,Lego,Origami
from train import evaluate_lego,evaluate_origami,ARMS
from decision import choose_threshold,aggregate
from geometry import restore
import zipfile,subprocess

def privacy(paths):
    needles=[os.environ.get(k,'') for k in ['USERPROFILE','USERNAME','COMPUTERNAME']]
    needles=[s for s in needles if len(s)>=2];findings=[]
    for p in paths:
        if p.suffix=='.pt':
            with zipfile.ZipFile(p) as z:data=b'\n'.join(z.read(n) for n in z.namelist() if n.endswith('.pkl'))
        else:data=p.read_bytes()
        for s in needles:
            if s.encode('utf-8') in data or s.encode('utf-16le') in data:findings.append(p.name)
    assert not findings,'Identity strings found in generated artifacts'
    return {'known_local_identity_matches':0,'files_scanned':len(paths),'scope':'Known local identity strings in generated text and checkpoint metadata, not a universal privacy guarantee','uploads':False}

def main():
    setup();base=foundation();c=torch.load(ROOT/'cache/lego.pt',weights_only=True);rows=read(ROOT/'cache/lego-records.json');by={r['path']:i for i,r in enumerate(rows)};aligns=read(ROOT/'cache/alignments.json');folds=read(ROOT/'results/lego/folds.json');counter={'checkpoints':0,'lego_scores':0,'positive_masks':0,'origami_scores':0,'cli_checks':0};proof=[]
    for task in ['lego','origami']:
        provenance=read(ROOT/'results'/task/'provenance.json');assert provenance['protocol_sha256']==sha(ROOT/'protocol.json')
        for name,digest in provenance['source_sha256'].items():
            if name=='run.py':
                # The only post-training change adds the calibration task to the launcher allowlist.
                original=(ROOT/name).read_bytes().replace(b",'calibrate'",b'')
                assert hashlib.sha256(original).hexdigest()==digest
            else:assert sha(ROOT/name)==digest,name
    assert sha(ROOT/'weights/dinov2_vits14_reg4_pretrain.pth')==read(ROOT/'cache/prepared.json')['foundation_sha256']
    for r in rows:
        assert sha(R/r['path'])==r['sha256']
        if r['mask']:assert sha(R/r['mask'])==r['mask_sha256']
    for fold in folds:
        held=fold['held'];dev=fold['development'];exclude={held,dev}
        for path in fold['fit_paths']+fold['fit_reference_paths']:assert rows[by[path]]['category'] not in exclude
        assert not(set(fold['fit_paths'])&set(fold['development_paths']+fold['test_paths']))
        assert all(rows[by[p]]['role']!='calibration' for p in fold['fit_paths'])
        for arm in ARMS:
            b=torch.load(ROOT/'results/lego'/f'{arm}-{held}.pt',weights_only=True);m=Lego(base,arm=='tuned_last_block').cuda();m.load_state_dict(b['state']);initial=base.blocks[-1].state_dict();deltas={k:float((v.detach().cpu()-initial[k.removeprefix('block.')]).abs().max()) for k,v in m.tail.state_dict().items() if k.startswith('block.')}
            assert all(abs(v-b['tail_delta'][k])<1e-7 for k,v in deltas.items())
            assert (max(deltas.values())>0)==(arm=='tuned_last_block');proof.append({'task':'lego','arm':arm,'held':held,'trainable_parameters':b['trainable_parameters'],'changed_block_tensors':sum(v>0 for v in deltas.values()),'max_block_delta':max(deltas.values())})
            vi=[by[p] for p in fold['development_paths']];vs,_=evaluate_lego(m,c,vi);t=choose_threshold([rows[i]['label'] for i in vi],vs);assert abs(t['threshold']-b['threshold'])<1e-7
            saved=[r for r in read(ROOT/'results/lego'/f'{arm}-predictions.json') if r['category']==held];ids=[by[r['path']] for r in saved];scores,maps=evaluate_lego(m,c,ids)
            for i,s,p,r in zip(ids,scores,maps,saved):
                assert abs(float(s)-r['score'])<1e-6;assert r['raw_error']==bool(s>b['threshold']);assert r['registration_success']==aligns[i]['success'];assert r['can_advance'] is False;counter['lego_scores']+=1
                if r['label']:
                    full=restore(F.interpolate(p[None],(48,48),mode='bilinear',align_corners=False)[0],c['sizes'][i]);gt=c['full_mask'][i]>.5;pred=full>.5;iou=float((pred&gt).sum())/max(1,int((pred|gt).sum()));assert abs(iou-r['iou'])<1e-7;counter['positive_masks']+=1
            counter['checkpoints']+=1;del m;torch.cuda.empty_cache()
    oc=torch.load(ROOT/'cache/origami.pt',weights_only=True);ors=read(ROOT/'cache/origami-records.json');sets={s:{r['sequence'] for r in ors if r['split']==s} for s in ['train','val','test']};assert not(sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test']);assert [len(sets[s]) for s in ['train','val','test']]==[19,4,4]
    for r in ors:assert sha(R/r['path'])==r['sha256']
    ids=[i for i,r in enumerate(ors) if r['split']=='test']
    for arm in ARMS:
        b=torch.load(ROOT/'results/origami'/f'{arm}.pt',weights_only=True);m=Origami(base,arm=='tuned_last_block').cuda();m.load_state_dict(b['state']);initial=base.blocks[-1].state_dict();deltas={k:float((v.detach().cpu()-initial[k.removeprefix('block.')]).abs().max()) for k,v in m.tail.state_dict().items() if k.startswith('block.')};assert all(abs(v-b['tail_delta'][k])<1e-7 for k,v in deltas.items());assert (max(deltas.values())>0)==(arm=='tuned_last_block');proof.append({'task':'origami','arm':arm,'trainable_parameters':b['trainable_parameters'],'changed_block_tensors':sum(v>0 for v in deltas.values()),'max_block_delta':max(deltas.values())})
        p=evaluate_origami(m,oc,ids);saved=read(ROOT/'results/origami'/f'{arm}-predictions.json');assert all(abs(float(s)-r['relative_progress'])<1e-6 and r['correctness_score'] is None and r['can_advance'] is False for s,r in zip(p,saved));counter['origami_scores']+=len(p);counter['checkpoints']+=1;del m;torch.cuda.empty_cache()
    # Live-image CLI checks independently recompute prefix features and registration.
    samples=[]
    for success,label in [(True,0),(True,1),(False,1)]:
        samples.append(next(i for i,r in enumerate(rows) if r['role']=='test' and r['label']==label and aligns[i]['success']==success))
    for arm in ARMS:
        saved={r['path']:r for r in read(ROOT/'results/lego'/f'{arm}-predictions.json')}
        for i in samples:
            r=rows[i];cmd=[sys.executable,str(ROOT/'run.py'),'predict','lego',str(R/r['path']),'--reference',str(R/aligns[i]['reference']),'--checkpoint',str(ROOT/'results/lego'/f"{arm}-{r['category']}.pt")];proc=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8');assert proc.returncode==0,'CLI failed';o=json.loads(proc.stdout);assert abs(o['raw_research_score']-saved[r['path']]['score'])<.003;assert o['can_advance'] is False and o['requires_retake']==(not aligns[i]['success']);assert o['registration_success'] or o['missing_candidate'] is None;counter['cli_checks']+=1
        r=ors[ids[0]];cmd=[sys.executable,str(ROOT/'run.py'),'predict','origami',str(R/r['path']),'--checkpoint',str(ROOT/'results/origami'/f'{arm}.pt')];proc=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8');assert proc.returncode==0,'Origami CLI failed';o=json.loads(proc.stdout);assert o['error_score'] is None and o['actual_wrong_fold_model']=='unavailable' and o['can_advance'] is False;counter['cli_checks']+=1
    cal=read(ROOT/'results/calibration/selection.json')
    for arm,foldmap in cal.items():
        for held,s in foldmap.items():
            assert s['choice']['option']=='original_development_threshold';assert sha(ROOT/'results/lego'/f'{arm}-{held}.pt')==s['checkpoint_sha256']
        assert read(ROOT/'results/calibration/metrics.json')[arm]['hits']==read(ROOT/'results/lego/metrics.json')[arm]['hits']
    older={'recall-v8-release.zip':'5bb81689a2e91ceb9d085219f71e9945b2a1992f05e9c62b6e1ad5b700e178d9','visibility-v9-release.zip':'9f024bc56d887fe0bd885cb6693d5f5b8d00236e4625d7b282e4b1208c52cddb'}
    for name,digest in older.items():assert sha(R.parent/'dist'/name)==digest
    paths=list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+[p for p in (ROOT/'results').rglob('*') if p.is_file() and p.suffix in ['.json','.py','.pt']];private=privacy(paths)
    report={'passed':True,**counter,'strict_held_and_development_category_gradient_exclusion':True,'origami_unseen_designs':sorted(sets['test']),'original_archives_unchanged':True,'vision_block_update_proof':proof,'privacy':private,'calibration_all_twelve_selected_original_threshold':True,'launcher_only_post_training_change':'Added calibrate command; original launcher hash reconstructed and verified','protocol_sha256':sha(ROOT/'protocol.json')};dump(ROOT/'results/verification.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':main()
