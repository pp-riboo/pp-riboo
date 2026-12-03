from utils26 import *

def main():
 assert read(ROOT/'results/verification.json')['passed'];metrics=read(ROOT/'results/metrics.json')['methods'];comparison={};promote=True
 for benchmark in ['legacy18','new15']:
  comparison[benchmark]={v:metrics[v][benchmark]['all'] for v in ['v23','v24','v25','v26']}
  old=comparison[benchmark]['v23'];new=comparison[benchmark]['v26'];promote &= new['object_precise5']>=old['object_precise5'] and new['object_bad10']<=old['object_bad10']
 deltas={}
 for benchmark in comparison:
  deltas[benchmark]={}
  for old in ['v23','v24','v25']:
   deltas[benchmark][old]={k:comparison[benchmark]['v26'][k]-comparison[benchmark][old][k] for k in ['object_precise5','object_bad10','accepted','abstained','region_iou','view_within30']}
 dump(ROOT/'results/comparison-deltas.json',{'same_frozen_repeated_benchmark':True,'comparisons':comparison,'v26_minus_baseline':deltas,'no_test_retuning':True})
 dump(ROOT/'results/promotion.json',{'training_complete':True,'comparison_complete':True,'replace_research_v23_baseline':bool(promote),'rule':read(ROOT/'head-protocol.json')['research_replacement_rule'],'app_applied':False,'all_weights_and_data_retained':True,'actual_assembly_error_labels':False,'new_independent_real_evaluation':False,'test_threshold_adjusted':False,'can_advance':False})
 print('Final comparison',comparison,flush=True);print('Research replacement rule passed',promote,'App applied False',flush=True)
if __name__=='__main__':main()
