"""Only selected research artifacts, no raw media or aborted experiments."""
from common import *
from verify import privacy
import zipfile,tempfile,subprocess,shutil

def main():
    project=R.parent;dist=project/'dist';archive=dist/'correspondence-v11-release.zip'
    if archive.exists():raise RuntimeError('Existing release preserved')
    files=list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+list((ROOT/'results').glob('*.json'))
    for sub in ['lego','followup']:files += [p for p in (ROOT/'results'/sub).rglob('*') if p.is_file() and p.suffix in ['.py','.pt','.json']]
    files += [project/'docs/correspondence-v11.md',R/'lego_mad/upstream-README.md',R/'lego_mad_v2/weights/resnet18-f37072fd.pth',R/'lego_mad_v3/weights/LICENSE-torchvision.txt',R/'generalization_v10/OPENCV-LICENSE.txt',R/'generalization_v10/OPENCV-THIRD-PARTY-LICENSE.txt',R/'generalization_v10/requirements-pose.txt'];files=sorted(set(files));assert all(p.is_file() and p.is_relative_to(project) for p in files)
    scan=privacy(files);dump(dist/'privacy-correspondence-v11-report.json',scan);manifest={'research_only':True,'can_advance':False,'files':[{'path':p.relative_to(project).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files],'excludes':['raw_photos','feature_caches','logs','environment','aborted_attempt'],'not_promoted':True}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in files:z.write(p,p.relative_to(project).as_posix())
        z.writestr('RELEASE-MANIFEST.json',json.dumps(manifest,indent=2))
    temp=Path(tempfile.mkdtemp(prefix='v11-isolated-',dir=dist)).resolve();assert temp.is_relative_to(dist.resolve());cases=[]
    try:
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():assert (temp/name).resolve().is_relative_to(temp)
            z.extractall(temp)
        for r in manifest['files']:assert sha(temp/r['path'])==r['sha256']
        rows=read(ROOT/'cache/records.json');alignment=read(R/'pose_v6/results/lego/alignments.json');export=temp/'research/correspondence_v11';env=dict(os.environ);env['PYTHONPATH']=str(R/'pose_v6/.deps');env['PYTHONDONTWRITEBYTECODE']='1'
        for arm in ['anchor96','matched96','matched_plus_sim','conditioned_real','conditioned_plus_sim']:
            for success in [True,False]:
                i=next(i for i,r in enumerate(rows) if r['domain']=='real' and r['role']=='test' and r['label'] and alignment[i]['success']==success);r=rows[i];follow=arm.startswith('conditioned');out=export/'results'/('followup' if follow else 'lego')
                cmd=[sys.executable,str(export/'predict_followup.py')] if follow else [sys.executable,str(export/'run.py'),'predict'];cmd += [str(R/r['path']),'--checkpoint',str(out/f"{arm}-{r['category']}.pt"),'--support',str(out/f'{arm}-normal-support.json')]
                if follow:cmd+=['--normalization',str(out/'feature-normalization.json')]
                for path in dict.fromkeys([alignment[i]['reference']]+alignment[i]['candidate_references']):cmd+=['--reference',str(R/path)]
                p=subprocess.run(cmd,cwd=temp,env=env,capture_output=True,text=True,encoding='utf-8');assert p.returncode==0,'Isolated CLI failed';o=json.loads(p.stdout);assert o['can_advance'] is False and o['requires_retake']==(not success);assert success or o['missing_candidate'] is None;cases.append({'arm':arm,'registration_success':success,'passed':True})
    finally:
        assert temp.is_relative_to(dist.resolve()) and temp.name.startswith('v11-isolated-');shutil.rmtree(temp)
    report={'passed':True,'archive':archive.name,'sha256':sha(archive),'bytes':archive.stat().st_size,'files':len(files)+1,'manifest_verified':len(files),'isolated_cli_cases':cases,'privacy':scan,'raw_media_in_archive':False,'uploaded':False,'dependencies':'Uses installed project Torch/CUDA and NumPy/OpenCV runtime, extracted code and weights only'};dump(dist/'correspondence-v11-release-verification.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
