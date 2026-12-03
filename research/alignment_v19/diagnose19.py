"""Post-lock failure diagnosis only; never feeds training or model selection."""
from utils19 import *
from collections import Counter
from PIL import ImageDraw

def main():
 setup();out=ROOT/'results';pred=read(out/'external-predictions.json');per=read(out/'external-per-image-metrics.json');metrics=read(out/'external-metrics.json');fg=torch.load(ROOT/'cache/external-foreground.pt',weights_only=True);refs=read(ROOT/'source/templates-external.json')['records'];sequences=sorted(refs);report={'post_evaluation_only':True,'used_for_retuning':False,'registration_reasons':{k:dict(Counter(r['registration']['reason'] for r in v)) for k,v in pred.items()},'oracle_direction_coverage':{'mean_deg':metrics['oracle_template_direction_mean_deg'],'max_deg':metrics['oracle_template_direction_max_deg']},'v19_groups':{}}
 for label,condition in [('foreground_iou_ge_half',lambda r:r['mask_iou']>=.5),('foreground_iou_below_half',lambda r:r['mask_iou']<.5)]:
  rows=[r for r in per['v19'] if condition(r)];report['v19_groups'][label]={'count':len(rows),'view_mean_deg':float(np.mean([r['view_angle'] for r in rows])),'view_within30':sum(r['view_angle']<=30 for r in rows)}
 preview=ROOT/'previews';preview.mkdir(exist_ok=True)
 # First frame of EVERY sequence, alphabetically ordered, not curated for success.
 for page in range(3):
  canvas=Image.new('RGB',(1000,6*220),'white');draw=ImageDraw.Draw(canvas)
  for row,seq in enumerate(sequences[page*6:page*6+6]):
   i=next(i for i,r in enumerate(pred['v19']) if r['sequence']==seq);r=pred['v19'][i];gtpath=ROOT/'public/mobilebrick'/seq/'mask'/f'{Path(r["path"]).stem}.png';im=rgb(ROOT/r['path'],200);gt=np.array(Image.open(gtpath).convert('L').resize((200,200)))>0;mask=cv2.resize(fg['v19'][i].float().numpy(),(200,200))>.5;overlay=im.copy();overlay[mask]=(overlay[mask].astype(float)*.5+np.array([255,30,30])*.5).astype('uint8');gtim=im.copy();gtim[gt]=(gtim[gt].astype(float)*.5+np.array([30,255,30])*.5).astype('uint8');ref=rgb(ROOT/refs[seq]['templates'][r['template']]['path'],200);old=rgb(ROOT/refs[seq]['templates'][pred['v18'][i]['template']]['path'],200)
   for col,a in enumerate([im,gtim,overlay,ref,old]):canvas.paste(Image.fromarray(a),(col*200,row*220+20))
   m=per['v19'][i];draw.text((2,row*220+3),f'{seq} | photo | GT green | prediction red | v19 render | v18 render ; IoU {m["mask_iou"]:.2f}, angle {m["view_angle"]:.1f}',fill='black')
  canvas.save(preview/f'external-diagnostic-{page+1}.png')
 dump(out/'post-evaluation-diagnosis.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
