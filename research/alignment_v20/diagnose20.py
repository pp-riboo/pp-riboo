"""Post-scoring diagnosis only; never used for selection or retraining."""
from utils20 import *
from collections import Counter
from PIL import ImageDraw

def main():
 setup();out=ROOT/'results';pred=read(out/'external-predictions.json');per=read(out/'per-image-metrics.json');fg=torch.load(ROOT/'cache/external-foreground.pt',weights_only=True);selection=read(out/'selection-before-external.json');refs=read(R/'alignment_v19/source/templates-external.json')['records'];report={'post_scoring_only':True,'retuning':False,'registration_reasons':{name:dict(Counter(r['registration']['reason'] for r in rows)) for name,rows in pred.items()},'v20_by_foreground_quality':{}}
 for benchmark in ['new15','legacy18']:
  report['v20_by_foreground_quality'][benchmark]={}
  for label,condition in [('mask_good',lambda r:r['mask_iou']>=.5),('mask_bad',lambda r:r['mask_iou']<.5)]:
   rows=[r for r in per['v20'] if r['benchmark']==benchmark and condition(r)];report['v20_by_foreground_quality'][benchmark][label]={'count':len(rows),'view_within30':sum(r['view_angle']<=30 for r in rows),'view_mean_deg':float(np.mean([r['view_angle'] for r in rows])) if rows else None}
 seqs=sorted(refs)
 for page in range(3):
  canvas=Image.new('RGB',(1000,6*220),'white');draw=ImageDraw.Draw(canvas)
  for row,seq in enumerate(seqs[page*6:page*6+6]):
   i=next(i for i,r in enumerate(pred['v20']) if r['sequence']==seq);r=pred['v20'][i];image=rgb(ROOT/r['path'],200);folder=R/'alignment_v19/public/mobilebrick'/seq;gt=np.array(Image.open(folder/'mask'/f'{Path(r["path"]).stem}.png').convert('L').resize((200,200)))>0;target=image.copy();target[gt]=(target[gt].astype(float)*.5+np.array([0,255,0])*.5).astype('uint8');panels=[image,target]
   for name in ['v19','v20']:
    threshold=selection['mask_threshold'] if name=='v20' else .5;mask=cv2.resize(fg[name][i].float().numpy(),(200,200))>threshold;a=image.copy();a[mask]=(a[mask].astype(float)*.5+np.array([255,0,0])*.5).astype('uint8');panels.append(a)
   panels.append(rgb(R/'alignment_v19'/refs[seq]['templates'][r['template']]['path'],200))
   for col,a in enumerate(panels):canvas.paste(Image.fromarray(a),(col*200,row*220+20))
   a,b=per['v19'][i],per['v20'][i];draw.text((2,row*220+2),f'{seq} photo / GT / v19 / v20 / v20 render ; IoU {a["mask_iou"]:.2f}->{b["mask_iou"]:.2f} ; angle {a["view_angle"]:.1f}->{b["view_angle"]:.1f}',fill='black')
  canvas.save(ROOT/f'previews/legacy-diagnostic-{page+1}.png')
 dump(out/'post-evaluation-diagnosis.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
