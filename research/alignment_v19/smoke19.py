"""CLI reproducibility, first image of first/last alphabetical test sequence."""
from utils19 import *
import subprocess

def main():
 setup();pred=read(ROOT/'results/external-predictions.json')['v19'];seqs=sorted({r['sequence'] for r in pred});checks=[]
 for seq in [seqs[0],seqs[-1]]:
  r=next(r for r in pred if r['sequence']==seq);run=subprocess.run([sys.executable,str(ROOT/'predict19.py'),str(ROOT/r['path']),'--mesh',str(ROOT/'public/mobilebrick'/seq/'mesh/gt_mesh.ply')],capture_output=True,text=True,encoding='utf-8');assert run.returncode==0,run.stderr;data=json.loads(run.stdout);diff=abs(data['research_v18_error_score_after_preprocessing']-r['error_score']);assert diff<1e-6;assert abs(data['view_similarity']-r['similarity'])<1e-6;assert data['can_advance'] is False and data['sift_registration_success']==r['registration']['success'];checks.append({'sequence':seq,'score_difference':diff,'similarity_difference':abs(data['view_similarity']-r['similarity']),'automatic_approval':data['can_advance'],'status':data['status']});print(seq,'CLI matched frozen prediction',flush=True)
 dump(ROOT/'results/cli-smoke.json',{'passed':True,'checks':checks,'used_for_retuning':False})

if __name__=='__main__':main()
