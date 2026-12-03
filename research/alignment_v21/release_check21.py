from utils21 import *
import zipfile,subprocess
def main():
 archive=R.parent/'dist/alignment-v21-release.zip';folder=ROOT/'cache/release-check-final';assert not folder.exists();folder.mkdir()
 with zipfile.ZipFile(archive) as z:
  manifest=json.loads(z.read('MANIFEST-SHA256.json'))
  for n,h in manifest.items():
   assert hashlib.sha256(z.read(n)).hexdigest()==h;p=(folder/n).resolve();assert p.is_relative_to(folder.resolve());p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(n))
 r=read(ROOT/'results/test-predictions.json')[0];photo=(OLD/r['path']).resolve();mesh=photo.parent.parent/'mesh/gt_mesh.ply';env=dict(os.environ);env['PYTHONPATH']=str(R/'pose_v6/.deps');env.update(HF_HUB_OFFLINE='1',WANDB_MODE='disabled',DO_NOT_TRACK='1');result=subprocess.run([sys.executable,str(folder/'alignment_v21/predict21.py'),str(photo),'--mesh',str(mesh)],cwd=folder,env=env,capture_output=True,text=True,encoding='utf-8');assert result.returncode==0,'Isolated inference failed: '+result.stderr;v=json.loads(result.stdout);delta=float(np.max(np.abs(np.array(v['direction'])-np.array(r['direction']))));assert delta<1e-6 and v['template']==r['template'] and v['registration']['accepted']==r['registration']['accepted'] and not v['can_advance'];dump(ROOT/'results/isolated-release-verification.json',{'passed':True,'archive_sha256':sha(archive),'manifest_members_verified':len(manifest),'direction_max_abs_difference':delta,'template_equal':True,'approval_false':True,'environment':'existing local CUDA and OpenCV dependency directory; bundled source and weights only','first_attempt':'Missing OpenCV dependency search path; corrected runner environment, model and frozen inference unchanged.','runtime_inputs':'previously public RGB/normal mesh, no GT or uploads'});print('Isolated release inference passed',delta,flush=True)
if __name__=='__main__':main()
