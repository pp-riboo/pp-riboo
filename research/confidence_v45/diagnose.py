"""Read-only post-evaluation error decomposition; never changes the policy."""
from confidence import *

def main():
 comparison=read(HERE/'comparison.json');pred={r['id']:r for r in read(HERE/'predictions.json')['rows']};summary={}
 for scope in ['previous32','fresh16','all']:
  rows=[r for r in comparison['rows'] if scope=='all' or r['scope']==scope];y=np.array([r['top_iou']>=.5 for r in rows],dtype=float);before=np.array([max(pred[r['id']]['rank_scores'] or [0.]) for r in rows]);after=np.array([pred[r['id']]['confidence'] or 0. for r in rows]);summary[scope]=dict(count=len(rows),correct_top_available=int(y.sum()),ranking_or_proposal_failures=int(len(y)-y.sum()),baseline_brier=float(np.mean((before-y)**2)),new_brier=float(np.mean((after-y)**2)),mean_confidence_correct=float(after[y==1].mean()) if y.sum() else None,mean_confidence_incorrect=float(after[y==0].mean()) if (y==0).sum() else None)
 histories=[]
 for r in read(HERE/'training.json')['models']:
  h=read(HERE/f'history-{r["seed"]}.json');histories.append(dict(seed=r['seed'],selected_epoch=r['selected_epoch'],selected_dev_bce=h[r['selected_epoch']-1]['dev_bce'],last_dev_bce=h[-1]['dev_bce'],last_train_bce=h[-1]['train_loss']))
 write(HERE/'diagnosis.json',dict(summary=summary,overfitting_check=histories,evaluation_used_for_training=False,weights_and_gate_unchanged=True));print(json.dumps(summary))
if __name__=='__main__':main()
