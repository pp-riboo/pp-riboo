"""Verify the isolated v9 archive, both research tasks, and unchanged v8 release."""
import hashlib,json,os,subprocess,sys,tempfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    archive=ROOT/'dist/visibility-v9-release.zip';manifest=read(ROOT/'dist/privacy-visibility-v9-report.json');assert sha(archive)==manifest['archive_sha256']
    previous=read(ROOT/'dist/privacy-recall-v8-report.json');assert sha(ROOT/'dist/recall-v8-release.zip')==previous['archive_sha256']
    base=ROOT/'tmp';base.mkdir(exist_ok=True);temporary=tempfile.TemporaryDirectory(prefix='visibility-release-',dir=base);target=Path(temporary.name).resolve();assert target.is_relative_to(base.resolve()) and base.resolve().is_relative_to(ROOT.resolve())
    try:
        with zipfile.ZipFile(archive) as z:
            assert set(z.namelist())=={r['path'] for r in manifest['files']}|{'README.txt'}
            for r in manifest['files']:
                data=z.read(r['path']);assert hashlib.sha256(data).hexdigest()==r['sha256'] and data==(ROOT/r['path']).read_bytes()
            for name in z.namelist():
                assert (target/name).resolve().is_relative_to(target);assert not any(p in ['cache','.deps'] for p in Path(name).parts);assert Path(name).suffix.lower() not in ['.jpg','.png','.mp4','.log','.env']
            z.extractall(target)
        cli=target/'research/visibility_v9/run.py';env={**os.environ,'PYTHONPATH':str(ROOT/'research/pose_v6/.deps')};count=0
        def invoke(task,row):
            cmd=[sys.executable,'-X','utf8',str(cli),task,str(ROOT/'research'/row['path'])]
            for p in row['references']:cmd.extend(['--reference',str(ROOT/'research'/p)])
            if task=='predict':cmd.extend(['--category',row['category']])
            else:cmd.extend(['--fold',str(row['held_view_group'])])
            result=subprocess.run(cmd,cwd=target,env=env,capture_output=True,text=True,encoding='utf-8',timeout=60);assert result.returncode==0,'Isolated research inference failed';return json.loads(result.stdout)
        data=ROOT/'research/visibility_v9/results';general=read(data/'lego/comparison.json')['rows']['finetuned_layer3'];adaptation=read(data/'adaptation/comparison.json')['rows']
        for task,rows in [('predict',general),('predict_adaptation',adaptation)]:
            for label in [0,1]:
                row=next(r for r in rows if r['label']==label and r['alignment_success']);ans=invoke(task,row);assert ans['source']=='model' and not ans['can_advance'];assert abs(ans['score']-row['score'])<2e-5;assert ans['raw_missing_prediction']==row['raw_error'];count+=1
            row=next(r for r in rows if not r['alignment_success']);ans=invoke(task,row);assert ans['source']=='unavailable' and ans['status']=='needs_retake' and ans['score'] is None and not ans['can_advance'];count+=1
    finally:
        assert target.is_relative_to(base.resolve()) and target!=base.resolve();temporary.cleanup()
    result={'all_checks_passed':True,'archive_files_verified':len(manifest['files']),'isolated_inference_cases':count,'both_tasks_failure_gated':True,'previous_v8_archive_unchanged':True,'known_local_identity_matches':manifest['known_local_identity_matches'],'raw_media_packages_cache_or_logs_included':False,'uploaded':False,'archive_sha256':manifest['archive_sha256']}
    (ROOT/'dist/visibility-v9-release-verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
