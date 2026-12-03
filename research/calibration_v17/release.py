import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *
from verify import privacy
import zipfile,tempfile,subprocess,shutil

def main():
    project=R.parent;dist=project/'dist';archive=dist/'calibration-v17-release.zip'
    if archive.exists():raise RuntimeError('Existing release preserved')
    files=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.py','.json','.md']]+[p for p in (ROOT/'results').rglob('*') if p.is_file() and p.suffix in ['.py','.json','.pt']]
    files += [project/'docs/calibration-v17.md',R/'lego_mad/upstream-README.md',R/'lego_mad_v2/weights/resnet18-f37072fd.pth',R/'lego_mad_v3/weights/LICENSE-torchvision.txt',R/'generalization_v10/OPENCV-LICENSE.txt',R/'generalization_v10/OPENCV-THIRD-PARTY-LICENSE.txt',R/'generalization_v10/requirements-pose.txt'];files=sorted(set(files));assert all(p.is_file() and p.resolve().is_relative_to(project.resolve()) for p in files);scan=privacy(files);dump(dist/'privacy-calibration-v17-report.json',scan)
    manifest={'research_only':True,'promoted':False,'can_advance':False,'files':[{'path':p.relative_to(project).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],'excludes':['raw_media','feature_caches','logs','environment'],'runtime':'Compatible installed Torch/CUDA and NumPy/OpenCV; public source data and prior research caches required for retraining'}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in files:z.write(p,p.relative_to(project).as_posix())
        z.writestr('RELEASE-MANIFEST.json',json.dumps(manifest,indent=2))
    temp=Path(tempfile.mkdtemp(prefix='v17-isolated-',dir=dist)).resolve();assert temp.is_relative_to(dist.resolve());cases=[]
    try:
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():assert (temp/name).resolve().is_relative_to(temp)
            z.extractall(temp)
        for r in manifest['files']:assert sha(temp/r['path'])==r['sha256']
        rows=read(R/'preservation_v12/cache/records.json');old=read(R/'pose_v6/results/lego/alignments.json');export=temp/'research/calibration_v17';env=dict(os.environ);env['PYTHONPATH']=str(R/'pose_v6/.deps');env['PYTHONDONTWRITEBYTECODE']='1'
        for family in ['v15','v16']:
            for policy in ['standard','cal10','reference_bank']:
                pred={r['path']:r for r in read(ROOT/'results'/family/f'{policy}-ensemble-predictions.json')};chosen=[]
                for success in [True,False]:chosen.append(next(i for i,r in enumerate(rows) if r['path'] in pred and pred[r['path']]['registration_success']==success))
                if family=='v16' and policy=='reference_bank':
                    for cat in ['Bird','Elephant','Pig','Unicorn']:chosen.append(next(i for i,r in enumerate(rows) if r['path'] in pred and r['category']==cat and r['label']))
                for i in sorted(set(chosen)):
                    r=rows[i];cmd=[sys.executable,str(export/'predict.py'),str(R/r['path']),'--work',r['category'],'--family',family,'--policy',policy];refs=list(dict.fromkeys([old[i]['reference']]+old[i]['candidate_references']))
                    for ref in refs:cmd+=['--reference',str(R/ref)]
                    proc=subprocess.run(cmd,cwd=temp,env=env,capture_output=True,text=True,encoding='utf-8');assert proc.returncode==0,'Isolated photo CLI failed';o=json.loads(proc.stdout);expected=pred[r['path']];success=expected['registration_success'];assert abs(o['model_score']-expected['score'])<.01 and o['registration_success']==success and not o['can_advance'] and o['status']=='uncertain';assert o['requires_retake']==(not success) and o['missing_candidate']==(expected['raw_error'] if success else None);cases.append({'family':family,'policy':policy,'category':r['category'],'label':r['label'],'registration_success':success,'passed':True});print('isolated photo',json.dumps(cases[-1]),flush=True)
    finally:
        assert temp.is_relative_to(dist.resolve()) and temp.name.startswith('v17-isolated-');shutil.rmtree(temp)
    report={'passed':True,'archive':archive.name,'sha256':sha(archive),'bytes':archive.stat().st_size,'files':len(files)+1,'manifest_verified':len(files),'isolated_photo_cli_cases':cases,'privacy':scan,'raw_media_in_archive':False,'uploaded':False};dump(dist/'calibration-v17-release-verification.json',report);print(json.dumps({k:v for k,v in report.items() if k!='isolated_photo_cli_cases'}),flush=True)
if __name__=='__main__':main()
