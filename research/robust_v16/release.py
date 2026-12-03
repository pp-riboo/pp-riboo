import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *
from verify import privacy
import zipfile,tempfile,subprocess,shutil

def main():
    project=R.parent;dist=project/'dist';archive=dist/'robust-v16-release.zip'
    if archive.exists():raise RuntimeError('Existing release preserved')
    files=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.py','.json','.md']]+[p for p in (ROOT/'results').rglob('*') if p.is_file() and p.suffix in ['.py','.json','.pt']]
    files += [project/'docs/robust-v16.md',R/'reference_v14/acquisition.json',R/'calibration_v15/acquisition.json',R/'lego_mad/upstream-README.md',R/'lego_mad_v2/weights/resnet18-f37072fd.pth',R/'lego_mad_v3/weights/LICENSE-torchvision.txt',R/'generalization_v10/OPENCV-LICENSE.txt',R/'generalization_v10/OPENCV-THIRD-PARTY-LICENSE.txt',R/'generalization_v10/requirements-pose.txt'];files=sorted(set(files));assert all(p.is_file() and p.resolve().is_relative_to(project.resolve()) for p in files);scan=privacy(files);dump(dist/'privacy-robust-v16-report.json',scan)
    manifest={'research_only':True,'promoted':False,'can_advance':False,'files':[{'path':p.relative_to(project).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],'excludes':['raw_media','feature_caches','preview_contact_sheets','logs','environment'],'runtime':'Compatible installed Torch/CUDA and NumPy/OpenCV; original public data and prior research caches required for retraining'}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in files:z.write(p,p.relative_to(project).as_posix())
        z.writestr('RELEASE-MANIFEST.json',json.dumps(manifest,indent=2))
    temp=Path(tempfile.mkdtemp(prefix='v16-isolated-',dir=dist)).resolve();assert temp.is_relative_to(dist.resolve());cases=[]
    try:
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():assert (temp/name).resolve().is_relative_to(temp)
            z.extractall(temp)
        for r in manifest['files']:assert sha(temp/r['path'])==r['sha256']
        rows=read(R/'preservation_v12/cache/records.json');old=read(R/'pose_v6/results/lego/alignments.json');export=temp/'research/robust_v16';env=dict(os.environ);env['PYTHONPATH']=str(R/'pose_v6/.deps');env['PYTHONDONTWRITEBYTECODE']='1'
        for arm in ['context','color_roi','multiscale','fivework']:
            pred={r['path']:r for r in read(ROOT/'results'/arm/'ensemble-predictions.json')};chosen=[]
            for success in [True,False]:chosen.append(next(i for i,r in enumerate(rows) if r['path'] in pred and pred[r['path']]['registration_success']==success))
            if arm=='multiscale':
                for cat in ['Bird','Scorpion','Unicorn','Pig','Elephant']:chosen.append(next(i for i,r in enumerate(rows) if r['path'] in pred and r['category']==cat and r['label']))
            for i in sorted(set(chosen)):
                r=rows[i];cmd=[sys.executable,str(export/'predict.py'),str(R/r['path']),'--work',r['category'],'--arm',arm];refs=list(dict.fromkeys([old[i]['reference']]+old[i]['candidate_references']))
                for ref in refs:cmd+=['--reference',str(R/ref)]
                proc=subprocess.run(cmd,cwd=temp,env=env,capture_output=True,text=True,encoding='utf-8');assert proc.returncode==0,'Isolated photo CLI failed';o=json.loads(proc.stdout);expected=pred[r['path']];success=expected['registration_success'];assert abs(o['model_score']-expected['score'])<.01 and o['registration_success']==success and not o['can_advance'] and o['status']=='uncertain';assert o['requires_retake']==(not success) and o['missing_candidate']==(expected['raw_error'] if success else None);cases.append({'arm':arm,'category':r['category'],'label':r['label'],'registration_success':success,'passed':True});print('isolated photo',json.dumps(cases[-1]),flush=True)
    finally:
        assert temp.is_relative_to(dist.resolve()) and temp.name.startswith('v16-isolated-');shutil.rmtree(temp)
    report={'passed':True,'archive':archive.name,'sha256':sha(archive),'bytes':archive.stat().st_size,'files':len(files)+1,'manifest_verified':len(files),'isolated_photo_cli_cases':cases,'privacy':scan,'raw_media_in_archive':False,'uploaded':False};dump(dist/'robust-v16-release-verification.json',report);print(json.dumps({k:v for k,v in report.items() if k!='isolated_photo_cli_cases'}),flush=True)
if __name__=='__main__':main()
