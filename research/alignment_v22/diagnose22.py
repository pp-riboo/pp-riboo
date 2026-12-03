from utils22 import *
from PIL import ImageDraw
def overlay(photo,mask,color):
 out=photo.copy();sel=mask>0;out[sel]=(out[sel]*.55+np.array(color)*.45).astype('uint8');return out
def main():
 assert (ROOT/'results/metrics.json').exists();pred=read(ROOT/'results/test-predictions.json');masks=torch.load(ROOT/'cache/test-masks.pt',weights_only=True);per=read(ROOT/'results/per-image-metrics.json');old={r['path']:r for r in per['v21']};new={r['path']:r for r in per['v22']};seen=set();panels=[];notes=[]
 for i,r in enumerate(pred):
  if r['benchmark']!='legacy18' or r['sequence'] in seen:continue
  seen.add(r['sequence']);photo=rgb(V20/r['path']);h,w=photo.shape[:2];height=round(h*320/w);photo=cv2.resize(photo,(320,height));a=cv2.resize(masks[i]['baseline'].numpy(),(320,height),interpolation=cv2.INTER_NEAREST);b=cv2.resize(masks[i]['selected'].numpy(),(320,height),interpolation=cv2.INTER_NEAREST);panel=Image.new('RGB',(960,height+28),(245,245,245));panel.paste(Image.fromarray(np.concatenate([photo,overlay(photo,a,(255,40,20)),overlay(photo,b,(0,180,255))],1)),(0,28));metric=new[r['path']];label='accepted' if metric['pose_accepted'] else 'abstain';err=metric['object_error_px224'];ImageDraw.Draw(panel).text((4,5),r['sequence']+f' | photo / v21 ROI / v22 ROI | {label} object-error={err:.1f}' if err is not None else r['sequence']+' | photo / v21 ROI / v22 ROI | abstain',fill=(0,0,0));panels.append(np.array(panel));notes.append({'path':r['path'],'v21':old[r['path']],'v22':metric})
 for start in range(0,len(panels),6):Image.fromarray(np.concatenate(panels[start:start+6],0)).save(ROOT/f'previews/first-frames-{start//6+1}.png')
 changes={}
 for bench in ['new15','legacy18']:
  paths=[r['path'] for r in per['v22'] if r['benchmark']==bench];changes[bench]={'v21_good5_now_abstained':sum(old[p]['object_precise5'] and not new[p]['pose_accepted'] for p in paths),'v21_good5_now_not_good5':sum(old[p]['object_precise5'] and not new[p]['object_precise5'] for p in paths),'v21_not_good5_recovered':sum(not old[p]['object_precise5'] and new[p]['object_precise5'] for p in paths),'v21_bad10_now_rejected':sum(old[p]['object_bad10'] and not new[p]['pose_accepted'] for p in paths),'v21_bad10_corrected_to5':sum(old[p]['object_bad10'] and new[p]['object_precise5'] for p in paths)}
 dump(ROOT/'results/post-score-diagnosis.json',{'changes':changes,'selection':'First evaluated photo of all18curated objects, no success cherry-picking','examples':notes,'post_score_no_retuning':True});print(changes,flush=True)
if __name__=='__main__':main()
