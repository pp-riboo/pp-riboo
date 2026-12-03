"""Verify isolated archive code with compatible project-local third-party dependencies."""
import hashlib,json,os,subprocess,sys,tempfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    archive=ROOT/'dist/recall-v8-release.zip';report=read(ROOT/'dist/privacy-recall-v8-report.json');assert sha(archive)==report['archive_sha256']
    prior=read(ROOT/'dist/privacy-image-v7-report.json');assert sha(ROOT/'dist/image-v7-release.zip')==prior['archive_sha256']
    base=ROOT/'tmp';base.mkdir(exist_ok=True);temporary=tempfile.TemporaryDirectory(prefix='recall-release-',dir=base);target=Path(temporary.name).resolve()
    assert target.is_relative_to(base.resolve()) and base.resolve().is_relative_to(ROOT.resolve())
    try:
        with zipfile.ZipFile(archive) as z:
            assert set(z.namelist())=={r['path'] for r in report['files']}|{'README.txt'}
            for row in report['files']:
                data=z.read(row['path']);assert hashlib.sha256(data).hexdigest()==row['sha256'];assert data==(ROOT/row['path']).read_bytes()
            for name in z.namelist():
                assert (target/name).resolve().is_relative_to(target);assert not any(p in ['cache','.deps'] for p in Path(name).parts);assert Path(name).suffix.lower() not in ['.jpg','.png','.mp4','.log','.env']
            z.extractall(target)
        cli=target/'research/recall_v8/run.py';env={**os.environ,'PYTHONPATH':str(ROOT/'research/pose_v6/.deps')}
        rows=read(ROOT/'research/recall_v8/results/lego/comparison.json')['rows']['v8_retrained_development_threshold']
        def invoke(row):
            result=subprocess.run([sys.executable,'-X','utf8',str(cli),'predict',str(ROOT/'research'/row['path']),'--reference',str(ROOT/'research'/row['reference']),'--category',row['category']],cwd=target,env=env,capture_output=True,text=True,encoding='utf-8',timeout=60)
            assert result.returncode==0,'Isolated inference failed';return json.loads(result.stdout)
        for label in [0,1]:
            row=next(r for r in rows if r['alignment_success'] and r['label']==label);response=invoke(row)
            assert response['source']=='model' and response['alignment_success'] and not response['can_advance'];assert abs(response['score']-row['score'])<1e-5
        row=next(r for r in rows if not r['alignment_success']);response=invoke(row)
        assert response['source']=='unavailable' and response['status']=='needs_retake' and response['score'] is None and not response['can_advance']
    finally:
        assert target.is_relative_to(base.resolve()) and target!=base.resolve();temporary.cleanup()
    result={'all_checks_passed':True,'archive_files_verified':len(report['files']),'isolated_inference_cases':3,'registration_failure_gated':True,'previous_v7_archive_unchanged':True,'known_local_identity_matches':report['known_local_identity_matches'],'raw_media_packages_cache_or_logs_included':False,'uploaded':False,'archive_sha256':report['archive_sha256']}
    (ROOT/'dist/recall-v8-release-verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
