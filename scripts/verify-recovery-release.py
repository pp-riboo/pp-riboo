"""Check the v5 archive and standalone inference without publishing anything."""
import hashlib,json,subprocess,sys,tempfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    archive=ROOT/'dist/recovery-v5-release.zip';report=read(ROOT/'dist/privacy-recovery-v5-report.json');assert sha(archive)==report['archive_sha256']
    prior=read(ROOT/'dist/privacy-pretraining-v4-report.json');assert sha(ROOT/'dist/pretraining-v4-release.zip')==prior['archive_sha256']
    base=ROOT/'tmp';base.mkdir(exist_ok=True);temporary=tempfile.TemporaryDirectory(prefix='recovery-release-',dir=base);target=Path(temporary.name).resolve()
    assert target.is_relative_to(base.resolve()) and base.resolve().is_relative_to(ROOT.resolve())
    try:
        with zipfile.ZipFile(archive) as z:
            assert set(z.namelist())=={r['path'] for r in report['files']}|{'README.txt'}
            for row in report['files']:
                data=z.read(row['path']);assert hashlib.sha256(data).hexdigest()==row['sha256'];assert data==(ROOT/row['path']).read_bytes()
            for name in z.namelist():
                assert (target/name).resolve().is_relative_to(target);assert Path(name).suffix.lower() not in ['.jpg','.png','.mp4','.log','.env']
            z.extractall(target)
        cli=target/'research/recovery_v5/predict.py'
        def invoke(args):
            result=subprocess.run([sys.executable,'-X','utf8',str(cli),*args],cwd=target,capture_output=True,text=True,encoding='utf-8',timeout=60)
            assert result.returncode==0,'Isolated inference failed';return json.loads(result.stdout)
        rows=read(ROOT/'research/recovery_v5/results/lego/comparison.json')['rows']
        for label in [0,1]:
            row=next(r for r in rows if r['category']=='Bird' and r['label']==label);response=invoke(['lego',str(ROOT/'research'/row['path']),'--category','Bird'])
            assert response['source']=='model' and response['backbone_frozen'] and not response['can_advance'];assert abs(response['score']-row['score'])<1e-5
        row=read(ROOT/'research/recovery_v5/results/origami/comparison.json')['rows'][0];response=invoke(['origami',str(ROOT/'research/domain_expansion/origami/extracted'/row['path'])])
        assert response['source']=='model' and response['dimensions']==512 and abs(response['embedding_norm']-1)<1e-5
        assert response['fold_error_source']=='unavailable' and response['fold_error_score'] is None and not response['can_advance']
    finally:
        assert target.is_relative_to(base.resolve()) and target!=base.resolve();temporary.cleanup()
    result={'all_checks_passed':True,'archive_files_verified':len(report['files']),'isolated_inference_cases':3,'previous_v4_archive_unchanged':True,'known_local_identity_matches':report['known_local_identity_matches'],'raw_media_or_logs_included':False,'uploaded':False,'archive_sha256':report['archive_sha256']}
    (ROOT/'dist/recovery-v5-release-verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
