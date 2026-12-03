"""Unpack into a new owned directory and verify the shipped inference dependencies."""
from utils19 import *
import subprocess,zipfile

def main():
 setup();release=read(ROOT/'results/release-verification.json');archive=R.parent/release['path'];assert sha(archive)==release['sha256'];target=ROOT/'cache/release-check';assert not target.exists(),'Existing check preserved';target.mkdir(parents=True);assert target.resolve().is_relative_to(ROOT.resolve())
 with zipfile.ZipFile(archive) as z:
  for name in z.namelist():assert (target/name).resolve().is_relative_to(target.resolve())
  z.extractall(target)
 for name,h in read(target/'MANIFEST-SHA256.json').items():assert sha(target/name)==h
 pred=read(ROOT/'results/external-predictions.json')['v19'];first=min(pred,key=lambda r:r['path']);env=dict(os.environ);env['PYTHONPATH']=str(R/'pose_v6/.deps');env.update(HF_HUB_OFFLINE='1',WANDB_MODE='disabled',DO_NOT_TRACK='1');run=subprocess.run([sys.executable,str(target/'alignment_v19/predict19.py'),str(ROOT/first['path']),'--mesh',str(ROOT/'public/mobilebrick'/first['sequence']/'mesh/gt_mesh.ply')],cwd=target,env=env,capture_output=True,text=True,encoding='utf-8');assert run.returncode==0,run.stderr;result=json.loads(run.stdout);difference=abs(result['research_v18_error_score_after_preprocessing']-first['error_score']);assert difference<1e-6;assert abs(result['view_similarity']-first['similarity'])<1e-6;assert result['can_advance'] is False;assert result['status']=='needs_retake';dump(ROOT/'results/isolated-release-verification.json',{'passed':True,'archive_sha256':release['sha256'],'manifest_files_verified':len(read(target/'MANIFEST-SHA256.json')),'model_and_source_loaded_from_extracted_archive':True,'existing_project_dependency_environment_used':True,'source_score_difference':difference,'can_advance':False,'status':result['status'],'uploads':False});print('Isolated archive inference matched frozen prediction; all approvals remain false.',flush=True)

if __name__=='__main__':main()
