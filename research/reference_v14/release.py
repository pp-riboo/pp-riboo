import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from roi import *
from verify import privacy
import zipfile,tempfile,subprocess,shutil

def main():
    project=R.parent;dist=project/'dist';archive=dist/'reference-v14-release.zip'
    if archive.exists():raise RuntimeError('Existing release preserved')
    files=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.py','.json','.md']]+[p for p in (ROOT/'results').rglob('*') if p.is_file() and p.suffix in ['.py','.json','.pt']]
    files += [project/'docs/reference-v14.md',R/'lego_mad/upstream-README.md',R/'lego_mad_v2/weights/resnet18-f37072fd.pth',R/'lego_mad_v3/weights/LICENSE-torchvision.txt',R/'generalization_v10/OPENCV-LICENSE.txt',R/'generalization_v10/OPENCV-THIRD-PARTY-LICENSE.txt',R/'generalization_v10/requirements-pose.txt'];files=sorted(set(files));assert all(p.is_file() and p.resolve().is_relative_to(project.resolve()) for p in files);scan=privacy(files);dump(dist/'privacy-reference-v14-report.json',scan)
    manifest={'research_only':True,'promoted':False,'can_advance':False,'files':[{'path':p.relative_to(project).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],'excludes':['raw_media','feature_caches','preview_contact_sheets','logs','environment'],'runtime':'Compatible installed Torch/CUDA and NumPy/OpenCV; original public data and v12 caches additionally needed for retraining'}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in files:z.write(p,p.relative_to(project).as_posix())
        z.writestr('RELEASE-MANIFEST.json',json.dumps(manifest,indent=2))
    temp=Path(tempfile.mkdtemp(prefix='v14-isolated-',dir=dist)).resolve();assert temp.is_relative_to(dist.resolve());cases=[]
    try:
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():assert (temp/name).resolve().is_relative_to(temp)
            z.extractall(temp)
        for r in manifest['files']:assert sha(temp/r['path'])==r['sha256']
        rows=read(R/'preservation_v12/cache/records.json');old=read(R/'pose_v6/results/lego/alignments.json');new={r['path']:r['new_success'] for r in read(ROOT/'results/aligned-records.json')};export=temp/'research/reference_v14';env=dict(os.environ);env['PYTHONPATH']=str(R/'pose_v6/.deps');env['PYTHONDONTWRITEBYTECODE']='1';tasks=[(task,'roi_support',policy,success) for task in ['classifiers','aligned'] for policy in ['original','normal90','matched'] for success in [True,False]]+[( 'classifiers',arm,'matched',True) for arm in ['all_centered','roi_centered']]
        for task,arm,policy,success in tasks:
            route=arm+'-ensemble';suffix={'original':'','normal90':'-normal90','matched':'-matched'}[policy];pred={r['path']:r for r in read(ROOT/'results'/task/f'{route}{suffix}-predictions.json')};i=next(i for i,r in enumerate(rows) if r['domain']=='real' and r['role']=='test' and r['label'] and (new[r['path']] if task=='aligned' else old[i]['success'])==success and (r['category']=='Pig' if success else True));r=rows[i];cmd=[sys.executable,str(export/'predict.py'),str(R/r['path']),'--work',r['category'],'--experiment',task,'--route',route,'--policy',policy];refs=list(dict.fromkeys([old[i]['reference']]+old[i]['candidate_references'])) if task=='aligned' else [old[i]['reference']]
            for ref in refs:cmd+=['--reference',str(R/ref)]
            proc=subprocess.run(cmd,cwd=temp,env=env,capture_output=True,text=True,encoding='utf-8');assert proc.returncode==0,f'Isolated CLI failed: {task}/{arm}/{policy}';o=json.loads(proc.stdout);assert abs(o['model_score']-pred[r['path']]['score'])<.01 and o['registration_success']==success and not o['can_advance'] and o['status']=='uncertain';assert o['requires_retake']==(not success) and (success or o['missing_candidate'] is None);cases.append({'experiment':task,'arm':arm,'policy':policy,'registration_success':success,'passed':True});print(json.dumps(cases[-1]),flush=True)
    finally:
        assert temp.is_relative_to(dist.resolve()) and temp.name.startswith('v14-isolated-');shutil.rmtree(temp)
    report={'passed':True,'archive':archive.name,'sha256':sha(archive),'bytes':archive.stat().st_size,'files':len(files)+1,'manifest_verified':len(files),'isolated_photo_cli_cases':cases,'privacy':scan,'raw_media_in_archive':False,'uploaded':False,'runtime':'Extracted code/weights only, existing installed runtime and external public test photos'};dump(dist/'reference-v14-release-verification.json',report);print(json.dumps({k:v for k,v in report.items() if k!='isolated_photo_cli_cases'}),flush=True)
if __name__=='__main__':main()
