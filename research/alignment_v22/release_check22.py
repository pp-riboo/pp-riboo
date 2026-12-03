from utils22 import *
import subprocess,zipfile
def main():
 archive=R.parent/'dist/alignment-v22-release.zip';folder=ROOT/'cache/release-check-final';assert not folder.exists();folder.mkdir();release=read(ROOT/'results/release-verification.json');assert sha(archive)==release['sha256']
 with zipfile.ZipFile(archive) as z:
  manifest=json.loads(z.read('MANIFEST-SHA256.json'))
  for n,h in manifest.items():
   b=z.read(n);assert hashlib.sha256(b).hexdigest()==h;p=(folder/n).resolve();assert p.is_relative_to(folder.resolve());p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
 r=read(ROOT/'results/test-predictions.json')[0];photo=(V20/r['path']).resolve();env=dict(os.environ);env['PYTHONPATH']=str(R/'pose_v6/.deps');env.update(HF_HUB_OFFLINE='1',WANDB_MODE='disabled',DO_NOT_TRACK='1');result=subprocess.run([sys.executable,str(folder/'alignment_v22/predict22.py'),str(photo),'--mesh',str(photo.parent.parent/'mesh/gt_mesh.ply')],cwd=folder,env=env,capture_output=True,text=True,encoding='utf-8');assert result.returncode==0,result.stderr;out=json.loads(result.stdout);expected=r['v22'];delta=float(np.max(np.abs(np.array(out['direction'])-np.array(expected['direction']))));assert delta<1e-6 and out['registration']['accepted']==expected['registration']['accepted'] and out['template']==expected['template'] and not out['can_advance'];dump(ROOT/'results/isolated-release-verification.json',{'passed':True,'archive_sha256':sha(archive),'manifest_members':len(manifest),'direction_max_abs_difference':delta,'existing_CUDA_OpenCV_environment_used':True,'source_and_all_weights_from_archive':True,'approval_false':True,'uploads':False});print('Isolated archive inference reproduced',delta,flush=True)
if __name__=='__main__':main()
