"""Verify v4 archive integrity and standalone actual-image inference; no uploads."""
import hashlib,json,subprocess,sys,tempfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    archive=ROOT/'dist/pretraining-v4-release.zip';report=read(ROOT/'dist/privacy-pretraining-v4-report.json')
    assert sha(archive)==report['archive_sha256']
    previous=read(ROOT/'dist/privacy-target-errors-v3-report.json')
    assert sha(ROOT/'dist/target-errors-v3-release.zip')==previous['archive_sha256']
    base=ROOT/'tmp';base.mkdir(exist_ok=True);temporary=tempfile.TemporaryDirectory(prefix='pretraining-release-',dir=base)
    target=Path(temporary.name).resolve()
    assert target.is_relative_to(base.resolve()) and base.resolve().is_relative_to(ROOT.resolve())
    try:
        with zipfile.ZipFile(archive) as z:
            assert set(z.namelist())=={r['path'] for r in report['files']}|{'README.txt'}
            for row in report['files']:
                data=z.read(row['path']);assert hashlib.sha256(data).hexdigest()==row['sha256']
                # No current file contains a known identity, so packaged files equal current sources.
                assert data==(ROOT/row['path']).read_bytes()
            for name in z.namelist():
                assert (target/name).resolve().is_relative_to(target)
                assert Path(name).suffix.lower() not in ['.jpg','.png','.mp4','.log','.env']
            z.extractall(target)
        cli=target/'research/pretraining_v4/predict.py'
        def invoke(args):
            result=subprocess.run([sys.executable,'-X','utf8',str(cli),*args],cwd=target,capture_output=True,text=True,encoding='utf-8',timeout=60)
            assert result.returncode==0,'Isolated inference failed'
            return json.loads(result.stdout)
        rows=read(ROOT/'research/pretraining_v4/results/lego/comparison.json')['rows']
        for label in [0,1]:
            row=next(r for r in rows if r['category']=='Bird' and r['label']==label)
            value=invoke(['lego',str(ROOT/'research'/row['path']),'--reference',str(ROOT/'research'/row['reference']),'--category','Bird'])
            assert value['source']=='model' and not value['can_advance']
            assert abs(value['score']-row['score'])<1e-5
        row=read(ROOT/'research/pretraining_v4/results/origami/comparison.json')['rows'][0]
        value=invoke(['origami',str(ROOT/'research/domain_expansion/origami/extracted'/row['path'])])
        assert value['source']=='model' and value['dimensions']==512 and abs(value['embedding_norm']-1)<1e-5
        assert value['fold_error_source']=='unavailable' and value['fold_error_score'] is None and not value['can_advance']
    finally:
        assert target.is_relative_to(base.resolve()) and target!=base.resolve()
        temporary.cleanup()
    result={'all_checks_passed':True,'archive_files_verified':len(report['files']),'isolated_inference_cases':3,
            'previous_v3_archive_unchanged':True,'known_local_identity_matches':report['known_local_identity_matches'],
            'uploaded':False,'raw_media_or_logs_included':False,'archive_sha256':report['archive_sha256']}
    (ROOT/'dist/pretraining-v4-release-verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
