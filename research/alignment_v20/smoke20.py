from utils20 import *
import subprocess

def main():
 pred=read(ROOT/'results/external-predictions.json')['v20'];new=[r for r in pred if r['benchmark']=='new15'];sequences=sorted({r['sequence'] for r in new});checks=[]
 for seq in [sequences[0],sequences[-1]]:
  row=next(r for r in new if r['sequence']==seq);run=subprocess.run([sys.executable,str(ROOT/'predict20.py'),str(ROOT/row['path']),'--mesh',str(ROOT/'public/mobilebrick'/seq/'mesh/gt_mesh.ply')],capture_output=True,text=True,encoding='utf-8');assert run.returncode==0,run.stderr;data=json.loads(run.stdout);diff=abs(data['frozen_v18_research_error_score']-row['error_score']);assert diff<1e-6;assert abs(data['view_similarity']-row['similarity'])<1e-6;assert data['can_advance'] is False;checks.append({'sequence':seq,'score_difference':diff,'similarity_difference':abs(data['view_similarity']-row['similarity']),'can_advance':False});print('CLI matches',seq,flush=True)
 dump(ROOT/'results/cli-smoke.json',{'passed':True,'checks':checks,'used_for_selection':False})

if __name__=='__main__':main()
