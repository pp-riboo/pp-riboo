from recovery_r1 import *
from metrics22 import assess_pose
import copy

@torch.inference_mode()
def main():
 setup();p=Recovery();policy=read(V26/'results/frozen.json')['policy'];selected={r['path']:r for r in read(V26/'source/selected.json')};rows=[r for r in read(V26/'source/pose-records.json') if r['split']=='dev'];out=[]
 for i,r in enumerate(rows):
  s=selected[r['path']];entry=torch.load(V26/r['cache'],weights_only=True);raw=copy.deepcopy(entry['raw']);raw['masks']=entry['masks'].numpy();scores=p.posehead(entry['features'].cuda()).sigmoid()[:,0].cpu().tolist()
  for c,v,ok in zip(raw['candidates'],scores,raw['pose_valid']):c['support_score']=float(v) if ok else 0.
  before=decide24(raw,policy)
  def original_error(result):
   if not result['registration']['accepted']:return None
   return float(entry['error'][entry['raw']['candidates'].index(next(c for c in entry['raw']['candidates'] if all(c[k]==result['registration'][k] for k in ['template','proposal','rotation_world_to_camera','translation'])))])
  old_error=original_error(before);raw=p.recover(R/s['path'],rgb(R/s['path']),raw,s['sequence'],R/s['mesh'],refs_for(s['sequence']));after=decide24(raw,policy)
  if after['registration'].get('recovered_proposal_zero'):err=assess_pose(after,s,p.reference_bank['mesh'])['object_error_px224']
  else:err=original_error(after)
  out.append({'path':r['path'],'before_error':old_error,'after_error':err,**raw['recovery']})
  if i%10==0:print('Development recovery',i+1,'/',len(rows),flush=True)
 def summary(key):
  e=[r[key] for r in out];return {'count':len(e),'good5':sum(x is not None and x<=5 for x in e),'bad10':sum(x is not None and x>10 for x in e),'accepted':sum(x is not None for x in e)}
 before=summary('before_error');after=summary('after_error');passed=after['good5']>=before['good5'] and after['bad10']<=before['bad10'];dump(ROOT/'results/development.json',{'gate_passed':passed,'before':before,'after':after,'mismatch_photos':sum(r['mask_mismatch'] for r in out),'added_candidates':sum(r['added_candidates'] for r in out),'policy_unchanged':True,'new_weight_training':False,'rows':out});print('Development gate',passed,before,after,flush=True)
if __name__=='__main__':main()
