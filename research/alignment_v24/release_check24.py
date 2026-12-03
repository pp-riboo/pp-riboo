from utils24 import *
import zipfile,subprocess

def main():
 archive=R.parent/'dist/alignment-v24-release.zip';release=read(ROOT/'results/release-verification.json');assert sha(archive)==release['sha256'];folder=ROOT/'cache/release-check';assert not folder.exists();folder.mkdir()
 with zipfile.ZipFile(archive) as z:
  manifest=json.loads(z.read('MANIFEST-SHA256.json'))
  for n,h in manifest.items():
   b=z.read(n);assert hashlib.sha256(b).hexdigest()==h;p=(folder/n).resolve();assert p.is_relative_to(folder.resolve());p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
 row=read(ROOT/'results/test-predictions.json')[0];photo=(V20/row['path']).resolve();env=dict(os.environ);env['PYTHONPATH']=str(R/'pose_v6/.deps');env.update(HF_HUB_OFFLINE='1',WANDB_MODE='disabled',DO_NOT_TRACK='1');p=subprocess.run([sys.executable,str(folder/'alignment_v24/predict24.py'),str(photo),'--mesh',str(photo.parent.parent/'mesh/gt_mesh.ply')],cwd=folder,env=env,capture_output=True,text=True,encoding='utf-8');assert p.returncode==0,p.stderr;out=json.loads(p.stdout);expected=row['v24'];diff=float(np.max(np.abs(np.array(out['direction'])-expected['direction'])));assert diff<1e-6 and out['registration']['accepted']==expected['registration']['accepted'] and out['selected_proposal']==expected['selected_proposal'] and not out['can_advance'];dump(ROOT/'results/isolated-release-verification.json',{'passed':True,'archive_sha256':sha(archive),'direction_max_abs_difference':diff,'manifest_members':len(manifest),'weights_and_inference_from_archive':True,'existing_local_CUDA_OpenCV_environment':True,'uploads':False});print('v24 isolated archive inference matched',diff,flush=True)
if __name__=='__main__':main()
