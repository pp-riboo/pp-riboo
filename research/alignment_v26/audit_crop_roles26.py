"""Development-only diagnosis of baseline crop versus proposal-zero mask roles."""
from utils26 import *
from detector20 import Detector

@torch.inference_mode()
def main():
 setup();m=Detector().cuda().eval();m.load_state_dict(torch.load(V20/'results/detector.pt',weights_only=True)['state']);selected={r['path']:r for r in read(ROOT/'source/selected.json')};rows=[r for r in read(ROOT/'source/region-records.json') if r['split']=='dev'];out=[]
 for r in rows:
  photo=rgb(R/r['path']);p=m(tensor(cv2.resize(photo,(320,320)))[None].cuda().float()).sigmoid()[0,0].cpu().numpy();fg=cv2.resize(p,(256,256))>.4;cache=torch.load(ROOT/r['cache'],weights_only=True);zero=cache['masks'][0].numpy()>0;expected=main_component(fg)>0;assert np.array_equal(zero,expected)
  def box_area(mask):
   yy,xx=np.where(mask)
   return int((xx.max()-xx.min()+1)*(yy.max()-yy.min()+1)) if len(xx) else 0
  out.append({'path':r['path'],'same_mask':bool(np.array_equal(fg,zero)),'full_to_proposal_zero_box_area':box_area(fg)/max(1,box_area(zero)),'outside_zero_foreground_fraction':float((fg&~zero).sum()/max(1,fg.sum()))})
 result={'scope':'Post-freeze development diagnostic only; no prediction, threshold or training change. Baseline crop uses full foreground; proposal zero is its main component. Different roles may inflate baseline crop, but effect on final correctness is not established by this audit.','photos':len(out),'different_masks':sum(not r['same_mask'] for r in out),'box_area_gt_1_2':sum(r['full_to_proposal_zero_box_area']>1.2 for r in out),'box_area_ratio_max':max(r['full_to_proposal_zero_box_area'] for r in out),'rows':out}
 dump(ROOT/'results/crop-role-audit.json',result);print({k:v for k,v in result.items() if k!='rows'},flush=True)
if __name__=='__main__':main()
