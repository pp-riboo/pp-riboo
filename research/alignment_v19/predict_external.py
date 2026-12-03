"""No external GT masks or poses are opened here. Score separately after inference."""
from pipeline19 import *
from baseline18 import Frozen18

def main():
 setup();out=ROOT/'results';assert not(out/'external-inference-start.json').exists();selection=read(out/'selection-before-external.json');templates=read(ROOT/'source/templates-external.json')['records'];files=[r for r in read(ROOT/'source/selection.json')['files'] if r['split']=='external' and '/image/' in r['name']];files.sort(key=lambda r:r['name']);assert len(files)==288
 for name in ['detector.pt','view.pt']:assert sha(out/name)==selection['checkpoints'][name]
 dump(out/'external-inference-start.json',{'selection_sha256':sha(out/'selection-before-external.json'),'protocol_sha256':sha(ROOT/'protocol.json'),'recipe_sha256':sha(ROOT/'recipe.json'),'inference_source_sha256':sha(Path(__file__)),'pipeline_source_sha256':sha(ROOT/'pipeline19.py'),'baseline_source_sha256':sha(ROOT/'baseline18.py'),'renderer_sha256':sha(ROOT/'render19.py'),'images':len(files),'test_masks_and_poses_used_for_inference':False});(out/'external-inference-source.py').write_bytes(Path(__file__).read_bytes());baseline=Frozen18();primary=Pipeline();control=Pipeline(control=True);pred={k:[] for k in ['v18','crop_frozen','v19']};masks={k:[] for k in pred}
 previous_sequence=None
 for i,item in enumerate(files):
  if item['sequence']!=previous_sequence:
   baseline.refs.clear();primary.references.clear();control.references.clear();previous_sequence=item['sequence']
  path=ROOT/'public/mobilebrick'/item['name'];seq=item['sequence'];refs=templates[seq]['templates'];old=baseline.predict(path,seq,refs);p=primary.predict(path,seq,refs);c=control.predict(path,seq,refs,foreground=p['foreground']);base={'path':path.relative_to(ROOT).as_posix(),'sequence':seq,'sha256':sha(path),'can_advance':False};pred['v18'].append({**base,'template':old['template'],'error_score':old['error_score'],'error_flag':old['research_error_flag'],'registration':old['registration'],'view_supported':False});masks['v18'].append(old['foreground'])
  for name,result in [('crop_frozen',c),('v19',p)]:
   reg,warped=sift_refine(result['color_crop'],result['reference_crop']);pair=torch.cat([tensor(result['color_crop']),tensor(warped)],0)[None];error=float(baseline.scores(pair)[0]);pred[name].append({**base,'template':result['template'],'similarity':result['similarity'],'crop':result['crop'],'view_supported':result['view_supported'],'registration':reg,'error_score':error,'error_flag':error>=selection['v18_error_threshold']});masks[name].append(result['foreground'])
  if i%16==0:print('Blind inference',i,'/',len(files),flush=True)
 dump(out/'external-predictions.json',pred);torch.save({k:torch.tensor(np.stack(v)).half() for k,v in masks.items()},ROOT/'cache/external-foreground.pt');dump(out/'external-inference-complete.json',{'predictions_sha256':sha(out/'external-predictions.json'),'foreground_sha256':sha(ROOT/'cache/external-foreground.pt'),'source_sha256':sha(Path(__file__)),'ground_truth_mask_or_pose_read':False});print('Blind inference complete; ground truth scoring is separate.',flush=True)
if __name__=='__main__':main()
