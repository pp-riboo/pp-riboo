"""Open new test GT only after all methods' predictions are frozen on disk."""
from utils19 import *
from view_model import rotation_errors

def mask_box(mask):
 yy,xx=np.where(mask)
 return None if not len(xx) else [xx.min(),yy.min(),xx.max()+1,yy.max()+1]
def box_iou(a,b):
 if a is None or b is None:return 0.
 area=lambda c:max(0,c[2]-c[0])*max(0,c[3]-c[1]);inter=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]);return float(inter/max(1,area(a)+area(b)-inter))
def summarize(rows):
 return {'count':len(rows),'mean_foreground_iou':float(np.mean([r['mask_iou'] for r in rows])),'median_foreground_iou':float(np.median([r['mask_iou'] for r in rows])),'mean_bbox_iou':float(np.mean([r['bbox_iou'] for r in rows])),'mask_iou_ge_half':sum(r['mask_iou']>=.5 for r in rows),'view_mean_deg':float(np.mean([r['view_angle'] for r in rows])),'view_median_deg':float(np.median([r['view_angle'] for r in rows])),'view_within30':sum(r['view_angle']<=30 for r in rows),'rotation_median_deg':float(np.median([r['rotation_error'] for r in rows])),'joint_mask_half_and_view30':sum(r['mask_iou']>=.5 and r['view_angle']<=30 for r in rows),'sift_registration_accepted':sum(r['registration_success'] for r in rows),'empirical_view_gate_accepted':sum(r['view_supported'] for r in rows),'accepted_gate_view_within30':sum(r['view_supported'] and r['view_angle']<=30 for r in rows),'diagnostic_normal_false_alarms':sum(r['error_flag'] for r in rows),'automatic_approvals':0}
def main():
 setup();out=ROOT/'results';assert not(out/'external-scoring-start.json').exists();done=read(out/'external-inference-complete.json');assert done['predictions_sha256']==sha(out/'external-predictions.json');assert done['foreground_sha256']==sha(ROOT/'cache/external-foreground.pt');dump(out/'external-scoring-start.json',{'source_sha256':sha(Path(__file__)),'frozen_predictions_sha256':done['predictions_sha256'],'mask_input_sha256':done['foreground_sha256'],'gt_access_started_after_prediction_completion':True});(out/'external-scoring-source.py').write_bytes(Path(__file__).read_bytes());pred=read(out/'external-predictions.json');foreground=torch.load(ROOT/'cache/external-foreground.pt',weights_only=True);templates=read(ROOT/'source/templates-external.json')['records'];per={};metrics={};oracle=[]
 for name,records in pred.items():
  values=[]
  for i,r in enumerate(records):
   seq=r['sequence'];stem=Path(r['path']).stem;folder=ROOT/'public/mobilebrick'/seq;target=np.array(Image.open(folder/'mask'/f'{stem}.png').convert('L').resize((256,256),Image.Resampling.NEAREST))>0;mask=foreground[name][i].numpy()>.5;intersection=(mask&target).sum();union=(mask|target).sum();pose=np.loadtxt(folder/'pose'/f'{stem}.txt');mesh=templates[seq];direction=pose[:3,3]-np.array(mesh['center']);direction/=np.linalg.norm(direction);ref=mesh['templates'][r['template']];angle=float(angular(direction,np.array(ref['direction'])));rot=float(rotation_errors(pose[:3,:3][None],np.array(ref['rotation'])[None])[0,0]);values.append({'path':r['path'],'sequence':seq,'mask_iou':float(intersection/max(1,union)),'bbox_iou':box_iou(mask_box(main_component(mask)),mask_box(target)),'view_angle':angle,'rotation_error':rot,'registration_success':r['registration']['success'],'view_supported':r['view_supported'],'error_flag':r['error_flag']})
   if name=='v18':oracle.append(float(angular(direction,np.array([x['direction'] for x in mesh['templates']])).min()))
  per[name]=values;metrics[name]={'all':summarize(values),'by_sequence':{s:summarize([r for r in values if r['sequence']==s]) for s in sorted({r['sequence'] for r in values})}};print(name,metrics[name]['all'],flush=True)
 dump(out/'external-per-image-metrics.json',per);dump(out/'external-metrics.json',{'methods':metrics,'oracle_template_direction_mean_deg':float(np.mean(oracle)),'oracle_template_direction_max_deg':float(np.max(oracle)),'normal_images_only':True,'missing_error_recall':None,'normal_only_reason':'Official MobileBrick is reconstruction/normal assembly data, not an error-labelled benchmark.','full6d_pose_claim':False,'test_retuning':False,'can_advance':False});print('External scoring complete; do not tune against these results.',flush=True)
if __name__=='__main__':main()
