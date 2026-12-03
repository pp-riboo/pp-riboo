from pipeline22 import *
from metrics22 import assess_pose,summary
def main():
 setup();assert not(ROOT/'results/frozen.json').exists();rows=read(ROOT/'source/development-records.json');groups={}
 for r in rows:
  if r['split']=='dev':groups.setdefault(r['sequence'],[]).append(r)
 selected=[]
 for seq,items in sorted(groups.items()):
  for origin in ['existing_v21','new_v22']:
   selected.extend(sorted([r for r in items if r['origin']==origin],key=lambda r:hashlib.sha256(('select22/'+r['path']).encode()).hexdigest())[:4])
 dump(ROOT/'source/selection-development.json',selected);manifest=read(V20/'source/templates-development.json')['records'];previous={str((V20/r['path']).resolve()):r for r in read(V21/'results/development-predictions.json')};p=Pipeline22();records=[];allmasks=[]
 for i,r in enumerate(selected):
  photo=R/r['path'];refs=[{**t,'path':str((V20/t['path']).resolve())} for t in manifest[r['sequence']]['templates']];result=p.predict(photo,r['sequence'],R/r['mesh'],refs,previous.get(str(photo.resolve())));allmasks.append(result.pop('masks'));result.pop('top_proposal_mask');records.append({**result,'path':r['path'],'sequence':r['sequence']});print('Development whole/target',i+1,'/',len(selected),flush=True)
 dump(ROOT/'results/development-candidates.json',records);torch.save([torch.tensor(a) for a in allmasks],ROOT/'cache/development-masks.pt');scores=read(ROOT/'results/verifier-development-scores.json');negative=read(ROOT/'source/verifier-records.json');neg=np.array([r['score'] for r in scores if negative[r['row']]['target_fraction']<=.1]);floor=float(np.quantile(neg,.95));thresholds=sorted(set([floor]+[x for x in [.2,.4,.6,.7,.8,.85,.9,.95,.98] if x>=floor]));candidates=[];meshes={}
 for threshold in thresholds:
  for frame in [.75,.9,.98]:
   values=[]
   for r,raw in zip(selected,records):
    if r['sequence'] not in meshes:meshes[r['sequence']]=normalized_mesh(R/r['mesh'])
    result=decide(raw,threshold,frame);value=assess_pose(result,r,meshes[r['sequence']]);gt=np.array(Image.open(R/r['mask']).convert('L').resize((256,256),Image.Resampling.NEAREST))>0;mask=allmasks[len(values)][result['selected_proposal']]>0;value['region_iou']=float((mask&gt).sum()/max(1,(mask|gt).sum()));values.append(value)
   metric=summary(values);utility=metric['object_precise5']-4*metric['object_bad10']-(metric['accepted']-metric['object_precise5']-metric['object_bad10']);candidates.append({'threshold':threshold,'min_frame':frame,'utility':utility,'metrics':metric,'synthetic_negative_accept_rate':float(np.mean(neg>=threshold))})
 best=max(candidates,key=lambda r:(r['utility'],r['metrics']['object_precise5'],-r['metrics']['object_bad10']));dump(ROOT/'results/development-selection.json',{'selected':best,'candidates':candidates,'negative_floor95':floor,'criterion':'correct object5 accepts -4*bad object10 accepts -ambiguous accepts; threshold >= dev synthetic negative95; ties favor correct recall.'});sources=['utils22.py','pipeline22.py','proposals22.py','whole22.py','verifier22.py','metrics22.py','development22.py','evaluate22.py','score22.py','blind_guard22.py','predict22.py','protocol.json'];dump(ROOT/'results/frozen.json',{'sources':{n:sha(ROOT/n) for n in sources},'models':{n:sha(ROOT/'results'/n) for n in ['ranker.pt','verifier.pt']},'sam_sha256':sha(ROOT/'weights/sam_vit_b_01ec64.pth'),'policy':best,'v21_frozen_sha256':sha(V21/'results/frozen.json'),'v20_predictions_sha256':sha(V20/'results/external-predictions.json'),'v21_predictions_sha256':sha(V21/'results/test-predictions.json'),'test_used_for_selection':False});print('Frozen policy',best,flush=True)
if __name__=='__main__':main()
