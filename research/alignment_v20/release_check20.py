from utils20 import *
import zipfile,subprocess

def main():
 release=read(ROOT/'results/release-verification.json');archive=R.parent/release['path'];assert sha(archive)==release['sha256'];target=ROOT/'cache/release-check';assert not target.exists();target.mkdir(parents=True);assert target.resolve().is_relative_to(ROOT.resolve())
 with zipfile.ZipFile(archive) as z:
  for name in z.namelist():assert (target/name).resolve().is_relative_to(target.resolve())
  z.extractall(target)
 for name,h in read(target/'MANIFEST-SHA256.json').items():assert sha(target/name)==h
 first=min([r for r in read(ROOT/'results/external-predictions.json')['v20'] if r['benchmark']=='new15'],key=lambda r:r['path']);env=dict(os.environ);env['PYTHONPATH']=str(R/'pose_v6/.deps');env.update(HF_HUB_OFFLINE='1',WANDB_MODE='disabled',DO_NOT_TRACK='1');run=subprocess.run([sys.executable,str(target/'alignment_v20/predict20.py'),str(ROOT/first['path']),'--mesh',str(ROOT/'public/mobilebrick'/first['sequence']/'mesh/gt_mesh.ply')],cwd=target,env=env,capture_output=True,text=True,encoding='utf-8');assert run.returncode==0,run.stderr;d=json.loads(run.stdout);diff=abs(d['frozen_v18_research_error_score']-first['error_score']);assert diff<1e-6 and abs(d['view_similarity']-first['similarity'])<1e-6 and d['can_advance'] is False;dump(ROOT/'results/isolated-release-verification.json',{'passed':True,'archive_sha256':release['sha256'],'manifest_files_verified':len(read(target/'MANIFEST-SHA256.json')),'model_and_source_loaded_from_extracted_archive':True,'existing_project_dependency_environment_used':True,'score_difference':diff,'can_advance':False,'uploads':False});print('Extracted archive inference matched frozen result.',flush=True)

if __name__=='__main__':main()
