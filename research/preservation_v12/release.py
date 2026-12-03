"""Allowlisted research release and isolated inference verification."""
from common import *
from verify import privacy
import zipfile,tempfile,subprocess,shutil

def main():
    project=R.parent;dist=project/'dist';archive=dist/'preservation-v12-release.zip'
    if archive.exists():raise RuntimeError('Existing release preserved')
    files=list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+list((ROOT/'results').glob('*.json'))
    for sub in ['lego','cycle','replicas']:
        files += [p for p in (ROOT/'results'/sub).rglob('*') if p.is_file() and p.suffix in ['.py','.pt','.json']]
    files += [project/'docs/preservation-v12.md',R/'lego_mad/upstream-README.md',R/'lego_mad_v2/weights/resnet18-f37072fd.pth',R/'lego_mad_v3/weights/LICENSE-torchvision.txt',R/'generalization_v10/OPENCV-LICENSE.txt',R/'generalization_v10/OPENCV-THIRD-PARTY-LICENSE.txt',R/'generalization_v10/requirements-pose.txt']
    files=sorted(set(files));assert all(p.is_file() and p.resolve().is_relative_to(project.resolve()) for p in files)
    scan=privacy(files);dump(dist/'privacy-preservation-v12-report.json',scan)
    manifest={'research_only':True,'can_advance':False,'files':[{'path':p.relative_to(project).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files],'excludes':['raw_photos','feature_caches','logs','environment'],'not_promoted':True}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in files:z.write(p,p.relative_to(project).as_posix())
        z.writestr('RELEASE-MANIFEST.json',json.dumps(manifest,indent=2))
    temp=Path(tempfile.mkdtemp(prefix='v12-isolated-',dir=dist)).resolve();assert temp.is_relative_to(dist.resolve());cases=[]
    try:
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():assert (temp/name).resolve().is_relative_to(temp)
            z.extractall(temp)
        for r in manifest['files']:assert sha(temp/r['path'])==r['sha256']
        rows=read(ROOT/'cache/records.json');alignment=read(R/'pose_v6/results/lego/alignments.json');export=temp/'research/preservation_v12'
        env=dict(os.environ);env['PYTHONPATH']=str(R/'pose_v6/.deps');env['PYTHONDONTWRITEBYTECODE']='1'
        tasks=[('lego',a,None) for a in ['matched_real','preserve_real','preserve_replace_sim','preserve_add_sim','preserve_filter_sim','preserve_guard_sim']]
        tasks += [('cycle',a,None) for a in ['anchor_only','cycle_real','cycle_guard_sim']]
        tasks += [('replicas','cycle_guard_sim',seed) for seed in [20261129,20261130]]
        for task,arm,seed in tasks:
            for success in ([True] if task=='replicas' else [True,False]):
                i=next(i for i,r in enumerate(rows) if r['domain']=='real' and r['role']=='test' and r['label'] and alignment[i]['success']==success and (r['category']=='Pig' if task=='replicas' else True))
                r=rows[i];out=export/'results'/task;stem=str(seed) if task=='replicas' else f"{arm}-{r['category']}";support=str(seed) if task=='replicas' else arm
                cmd=[sys.executable,str(export/'run.py'),'predict'] if task=='lego' else [sys.executable,str(export/'predict_cycle.py')]
                cmd += [str(R/r['path']),'--checkpoint',str(out/f'{stem}.pt'),'--support',str(out/f'{support}-normal-support.json'),'--normalization',str(export/'results'/('normalization.json' if task=='lego' else 'cycle-normalization.json'))]
                refs=list(dict.fromkeys([alignment[i]['reference']]+alignment[i]['candidate_references'])) if task=='lego' else [alignment[i]['reference']]
                for path in refs:cmd+=['--reference',str(R/path)]
                p=subprocess.run(cmd,cwd=temp,env=env,capture_output=True,text=True,encoding='utf-8');assert p.returncode==0,f'Isolated CLI failed: {task}/{arm}'
                o=json.loads(p.stdout);assert o['can_advance'] is False and o['requires_retake']==(not success);assert success or o['missing_candidate'] is None
                predictions=read(ROOT/'results'/task/(f'{seed}-predictions.json' if task=='replicas' else f'{arm}-predictions.json'))
                original=next(x for x in predictions if x['path']==r['path']);assert abs(o['raw_map_score']-original['raw_map_score'])<.003 and abs(o['normal_standardized_score']-original['score'])<.01
                cases.append({'task':task,'arm':arm,'seed':seed,'registration_success':success,'passed':True});print(json.dumps(cases[-1]),flush=True)
    finally:
        assert temp.is_relative_to(dist.resolve()) and temp.name.startswith('v12-isolated-');shutil.rmtree(temp)
    report={'passed':True,'archive':archive.name,'sha256':sha(archive),'bytes':archive.stat().st_size,'files':len(files)+1,'manifest_verified':len(files),'isolated_cli_cases':cases,'privacy':scan,'raw_media_in_archive':False,'uploaded':False,'dependencies':'Uses installed project Torch/CUDA and NumPy/OpenCV runtime; extracted code and weights only; external public photos are test inputs'}
    dump(dist/'preservation-v12-release-verification.json',report);print(json.dumps({k:v for k,v in report.items() if k!='isolated_cli_cases'}),flush=True)
if __name__=='__main__':main()
