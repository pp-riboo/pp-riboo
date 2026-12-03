import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from experiment import *
from verify import privacy
import zipfile,tempfile,subprocess,shutil

def main():
    project=R.parent;dist=project/'dist';archive=dist/'stability-v13-release.zip'
    if archive.exists():raise RuntimeError('Existing release preserved')
    files=list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+[p for p in (ROOT/'results').rglob('*') if p.is_file() and p.suffix in ['.py','.pt','.json']]
    files += [project/'docs/stability-v13.md',R/'lego_mad/upstream-README.md',R/'lego_mad_v2/weights/resnet18-f37072fd.pth',R/'lego_mad_v3/weights/LICENSE-torchvision.txt',R/'generalization_v10/OPENCV-LICENSE.txt',R/'generalization_v10/OPENCV-THIRD-PARTY-LICENSE.txt',R/'generalization_v10/requirements-pose.txt']
    files=sorted(set(files));assert all(p.is_file() and p.resolve().is_relative_to(project.resolve()) for p in files);scan=privacy(files);dump(dist/'privacy-stability-v13-report.json',scan)
    manifest={'research_only':True,'promoted':False,'can_advance':False,'files':[{'path':p.relative_to(project).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],'excludes':['raw_media','feature_caches','logs','environment'],'inference_dependencies':'Installed compatible Torch/CUDA, NumPy/OpenCV runtime; original public data and v12 caches additionally required for retraining'}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in files:z.write(p,p.relative_to(project).as_posix())
        z.writestr('RELEASE-MANIFEST.json',json.dumps(manifest,indent=2))
    temp=Path(tempfile.mkdtemp(prefix='v13-isolated-',dir=dist)).resolve();assert temp.is_relative_to(dist.resolve());cases=[]
    try:
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():assert (temp/name).resolve().is_relative_to(temp)
            z.extractall(temp)
        for r in manifest['files']:assert sha(temp/r['path'])==r['sha256']
        rows=read(V12/'cache/records.json');align=read(R/'pose_v6/results/lego/alignments.json');export=temp/'research/stability_v13';env=dict(os.environ);env['PYTHONPATH']=str(R/'pose_v6/.deps');env['PYTHONDONTWRITEBYTECODE']='1'
        routes=[f'{a}-ensemble-{r}' for a in ARMS for r in ['original','floor']]+['image-ensemble-original','image-ensemble-floor']
        for route in routes:
            image_route=route.startswith('image-');pred={r['path']:r for r in read(ROOT/'results'/('image' if image_route else '')/f'{route}-predictions.json')}
            for success in [True,False]:
                i=next(i for i,r in enumerate(rows) if r['domain']=='real' and r['role']=='test' and r['label'] and align[i]['success']==success and (r['category']=='Pig' if success else True));r=rows[i];cmd=[sys.executable,str(export/('predict_image.py' if image_route else 'predict.py')),str(R/r['path']),'--reference',str(R/align[i]['reference']),'--work',r['category'],'--route',route];proc=subprocess.run(cmd,cwd=temp,env=env,capture_output=True,text=True,encoding='utf-8');assert proc.returncode==0,f'Isolated CLI failed: {route}';o=json.loads(proc.stdout);score=o['model_score' if image_route else 'normal_standardized_score'];assert abs(score-pred[r['path']]['score'])<.01 and not o['can_advance'] and o['status']=='uncertain' and o['requires_retake']==(not success);assert success or o['missing_candidate'] is None;cases.append({'route':route,'registration_success':success,'passed':True});print(json.dumps(cases[-1]),flush=True)
    finally:
        assert temp.is_relative_to(dist.resolve()) and temp.name.startswith('v13-isolated-');shutil.rmtree(temp)
    report={'passed':True,'archive':archive.name,'sha256':sha(archive),'bytes':archive.stat().st_size,'files':len(files)+1,'manifest_verified':len(files),'isolated_photo_cli_cases':cases,'privacy':scan,'uploaded':False,'raw_media_in_archive':False,'runtime':'Extracted code/weights only; existing project runtime dependencies and external public test input photos'};dump(dist/'stability-v13-release-verification.json',report);print(json.dumps({k:v for k,v in report.items() if k!='isolated_photo_cli_cases'}),flush=True)
if __name__=='__main__':main()
