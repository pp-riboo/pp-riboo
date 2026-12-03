"""Allowlisted research release; no raw photos, caches, logs or identity metadata."""
from common import *
from verify import privacy
import zipfile, tempfile, subprocess, shutil

def main():
    project=R.parent;dist=project/'dist';dist.mkdir(exist_ok=True);archive=dist/'generalization-v10-release.zip'
    if archive.exists():raise RuntimeError('Existing archive preserved')
    files=list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+list(ROOT.glob('*LICENSE*.txt'))+[ROOT/'requirements-pose.txt']
    files += [p for p in (ROOT/'results').rglob('*') if p.is_file() and p.suffix in ['.json','.pt','.py']]
    files += [ROOT/'weights/dinov2_vits14_reg4_pretrain.pth']
    files += [ROOT/r['path'] for r in read(ROOT/'acquisition.json')['source_files']]
    files += [project/'docs/generalization-v10.md',R/'purelandfold/README.md',R/'lego_mad/upstream-README.md']
    files=sorted(set(files));assert all(p.is_relative_to(project) and p.is_file() for p in files)
    scan=privacy([p for p in files if p.suffix in ['.py','.json','.txt','.md','.pt']]);dump(dist/'privacy-generalization-v10-report.json',scan)
    manifest={'kind':'research_only_not_for_approval','files':[{'path':p.relative_to(project).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],'excluded':['raw_media','feature_cache','logs','virtual_environments','personal_data'],'sources':'research/generalization_v10/sources.json'}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in files:z.write(p,p.relative_to(project).as_posix())
        z.writestr('RELEASE-MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    # Extract into a validated project-only temporary directory and run without original code/weights.
    temp=Path(tempfile.mkdtemp(prefix='v10-isolated-',dir=dist)).resolve();assert temp.is_relative_to(dist.resolve())
    cases=[]
    try:
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():assert (temp/name).resolve().is_relative_to(temp)
            z.extractall(temp)
        for entry in manifest['files']:assert sha(temp/entry['path'])==entry['sha256']
        lego=read(ROOT/'cache/lego-records.json');aligns=read(ROOT/'cache/alignments.json');orig=read(ROOT/'cache/origami-records.json');export=temp/'research/generalization_v10'
        env=dict(os.environ);env['PYTHONPATH']=str(R/'pose_v6/.deps');env['PYTHONDONTWRITEBYTECODE']='1'
        for arm in ['frozen_dino','tuned_last_block']:
            for success in [True,False]:
                i=next(i for i,r in enumerate(lego) if r['role']=='test' and r['label']==1 and aligns[i]['success']==success);r=lego[i]
                cmd=[sys.executable,str(export/'run.py'),'predict','lego',str(R/r['path']),'--reference',str(R/aligns[i]['reference']),'--checkpoint',str(export/'results/lego'/f"{arm}-{r['category']}.pt")];p=subprocess.run(cmd,cwd=temp,env=env,capture_output=True,text=True,encoding='utf-8');assert p.returncode==0,'Isolated LEGO inference failed';o=json.loads(p.stdout);assert o['can_advance'] is False and o['requires_retake']==(not success);assert success or o['missing_candidate'] is None;cases.append({'task':'lego','arm':arm,'registration_success':success,'passed':True})
            r=next(r for r in orig if r['split']=='test');cmd=[sys.executable,str(export/'run.py'),'predict','origami',str(R/r['path']),'--checkpoint',str(export/'results/origami'/f'{arm}.pt')];p=subprocess.run(cmd,cwd=temp,env=env,capture_output=True,text=True,encoding='utf-8');assert p.returncode==0,'Isolated origami inference failed';o=json.loads(p.stdout);assert o['can_advance'] is False and o['error_score'] is None;cases.append({'task':'origami','arm':arm,'passed':True})
    finally:
        assert temp.is_relative_to(dist.resolve()) and temp.name.startswith('v10-isolated-');shutil.rmtree(temp)
    report={'passed':True,'archive':archive.name,'sha256':sha(archive),'bytes':archive.stat().st_size,'files':len(files)+1,'manifest_hashes_verified':len(files),'isolated_cli_cases':cases,'privacy':scan,'runtime_dependencies':'Existing project Torch/CUDA and OpenCV/NumPy runtime; code and all model weights loaded exclusively from extracted archive','raw_media_in_archive':False,'uploaded':False}
    dump(dist/'generalization-v10-release-verification.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':main()
