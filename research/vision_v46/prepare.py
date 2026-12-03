"""Read only MobileBrick train/dev source photos; preserve native geometry."""
from model import *

def main():
 setup(4601);assert not(V46/'data.pt').exists();rows=read(RESEARCH/'alignment_v24/source/real-records.json');oldrows=read(RESEARCH/'alignment_v22/source/development-records.json');assert len(rows)==len(oldrows) and all(a['sequence']==b['sequence'] and a['split']==b['split'] for a,b in zip(rows,oldrows));seqs=sorted({r['sequence'] for r in rows});labels=torch.tensor([seqs.index(r['sequence']) for r in rows]);tr=torch.tensor([i for i,r in enumerate(rows) if r['split']=='train']);dv=torch.tensor([i for i,r in enumerate(rows) if r['split']=='dev']);assert not set(labels[tr].tolist())&set(labels[dv].tolist())
 queries=[];near=[];oldpairs=torch.load(RESEARCH/'alignment_v22/cache/ranking-pairs.pt',weights_only=True)
 for i,r in enumerate(rows):
  image=np.array(Image.open(RESEARCH/r['path']).convert('RGB'));mask=np.array(Image.open(RESEARCH/r['mask']).convert('L'))>0;assert mask.shape==image.shape[:2];a,_=crop(image,mask);queries.append(tensor(a));ref=oldpairs['reference'][i].permute(1,2,0).numpy();b,_=crop(ref,ref.min(2)<225);near.append(tensor(b))
  if i%500==0:print('native training crops',i,'/',len(rows),flush=True)
 del oldpairs
 templates=read(RESEARCH/'alignment_v20/source/templates-development.json')['records'];banks=[]
 for i,seq in enumerate(seqs):
  views=[]
  for t in templates[seq]['templates']:
   if t['roll_quarter_turns']!=0:continue
   a=np.array(Image.open((RESEARCH/'alignment_v20'/t['path']).resolve()).convert('RGB'));a,_=crop(a,a.min(2)<225);views.append(tensor(a))
  banks.append(torch.stack(views))
  if i%20==0:print('canonical references',i,'/',len(seqs),flush=True)
 data=dict(query=torch.stack(queries),near=torch.stack(near),references=torch.stack(banks),labels=labels,train=tr,dev=dv);torch.save(data,V46/'data.pt');write(V46/'data-manifest.json',dict(train_photos=len(tr),dev_photos=len(dv),train_objects=len(set(labels[tr].tolist())),dev_objects=len(set(labels[dv].tolist())),native_aspect=True,crop_margin=1.2,reference_views=72,rolls=4,source_rows_sha256=sha(RESEARCH/'alignment_v24/source/real-records.json'),parent_pairs_sha256=sha(RESEARCH/'alignment_v22/cache/ranking-pairs.pt'),sequences=seqs,test_photos_read=False));print('native cache ready',flush=True)
if __name__=='__main__':main()
