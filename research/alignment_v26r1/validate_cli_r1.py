from utils_r1 import *
import subprocess

def main():
 rows=read(ROOT/'results/test-predictions.json');choices=[r for r in rows if r['benchmark']=='new15' and r['v26r1']['registration'].get('recovered_proposal_zero')];choices=choices or [r for r in rows if r['v26r1']['registration'].get('recovered_proposal_zero')];assert choices;r=choices[0];photo=V20/r['path'];mesh=photo.parent.parent/'mesh/gt_mesh.ply'
 p=subprocess.run([sys.executable,str(ROOT/'predict_r1.py'),str(photo),'--mesh',str(mesh)],cwd=R.parent,capture_output=True,text=True,encoding='utf-8',errors='replace');output=p.stdout;error=p.stderr
 for key in ['USERPROFILE','USERNAME','COMPUTERNAME']:
  value=os.environ.get(key)
  if value:output=output.replace(value,'<local>');error=error.replace(value,'<local>')
 (ROOT/'results/cli-stderr.log').write_text(error.replace(str(R.parent),'<project>'),encoding='utf-8');assert p.returncode==0,'Recovery CLI failed; see redacted local log';cli=json.loads(output);dump(ROOT/'results/cli-prediction.json',cli);expected=r['v26r1'];difference=float(np.max(np.abs(np.array(cli['direction'])-np.array(expected['direction']))));passed=difference<1e-6 and cli['registration']['accepted']==expected['registration']['accepted'] and cli['selected_proposal']==expected['selected_proposal'] and bool(cli['registration'].get('recovered_proposal_zero'))
 result={'passed':passed,'path':photo.resolve().relative_to(R).as_posix(),'direction_max_difference':difference,'recovered_candidate_exercised':bool(cli['registration'].get('recovered_proposal_zero')),'all_can_advance_false':not cli['can_advance'] and not expected['can_advance'],'cli_source_sha256':sha(ROOT/'predict_r1.py'),'validator_sha256':sha(Path(__file__)),'frozen_sha256':sha(ROOT/'results/frozen.json'),'output_sha256':sha(ROOT/'results/cli-prediction.json')};dump(ROOT/'results/cli-check.json',result);print(result,flush=True);assert passed and result['all_can_advance_false']
if __name__=='__main__':main()
