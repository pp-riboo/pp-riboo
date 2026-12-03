"""Post-score analysis. Never changes frozen inference or selects another model."""
from utils24 import *

def main():
 per=read(ROOT/'results/per-image-metrics.json');pred={r['path']:r for r in read(ROOT/'results/test-predictions.json')};old={r['path']:r for r in per['v23']};groups={}
 for benchmark in ['legacy18','new15']:
  rows=[r for r in per['v24'] if r['benchmark']==benchmark];notes=[]
  for r in rows:
   before=old[r['path']];p=pred[r['path']];raw=p['raw'];selected=p['v24']['selected_proposal'];notes.append({'path':r['path'],'sequence':r['sequence'],'v23_good5':before['object_precise5'],'v24_good5':r['object_precise5'],'v23_bad10':before['object_bad10'],'v24_bad10':r['object_bad10'],'v23_iou':before['region_iou'],'v24_iou':r['region_iou'],'new_detector_region_selected':selected>=raw['old_proposals'],'region_changed':selected!=raw['previous_ranked_proposal'],'abstention_reason':p['v24']['registration'].get('reason'),'rotation_error_degrees':r['rotation_error']})
  groups[benchmark]={'old_good_retained':sum(r['v23_good5'] and r['v24_good5'] for r in notes),'old_good_lost':sum(r['v23_good5'] and not r['v24_good5'] for r in notes),'new_good':sum(not r['v23_good5'] and r['v24_good5'] for r in notes),'old_wrong_removed':sum(r['v23_bad10'] and not r['v24_bad10'] for r in notes),'new_wrong':sum(not r['v23_bad10'] and r['v24_bad10'] for r in notes),'new_detector_selected':sum(r['new_detector_region_selected'] for r in notes),'details':notes}
 dump(ROOT/'results/post-score-diagnosis.json',{'post_score_only':True,'no_retraining_or_policy_change':True,'groups':groups});print({k:{n:v for n,v in g.items() if n!='details'} for k,g in groups.items()},flush=True)
if __name__=='__main__':main()
