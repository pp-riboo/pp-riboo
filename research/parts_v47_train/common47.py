from pathlib import Path
import sys,importlib.util
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parent;DATA=RESEARCH/'parts_v47'
spec=importlib.util.spec_from_file_location('cnn46',RESEARCH/'vision_v46/model.py');cnn46=importlib.util.module_from_spec(spec);sys.modules[spec.name]=cnn46;spec.loader.exec_module(cnn46)
from cnn46 import *

def letterbox(image,size=224):
 image=image.convert('RGB');w,h=image.size;scale=(size/1.15)/max(w,h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale));a=np.full((size,size,3),238,np.uint8);pixels=np.array(image.resize((nw,nh),Image.Resampling.BILINEAR));x,y=(size-nw)//2,(size-nh)//2;a[y:y+nh,x:x+nw]=pixels;return tensor(a)

def rows():
 manifest=read(DATA/'manifest.json');return manifest if isinstance(manifest,list) else manifest['rows']

def identity(row):return str(row.get('canonical_family',row['part_id']))

def samples(role):
 return [r for r in rows() if r['split']==role]

def load_images(records):
 images=[]
 for row in records:
  path=(DATA/row['path']).resolve();assert path.is_relative_to(DATA.resolve());assert sha(path)==row['sha256'];images.append(letterbox(Image.open(path)))
 return torch.stack(images)

def contrastive(scores,positive):
 return .5*((torch.logsumexp(scores,1)-torch.logsumexp(scores.masked_fill(~positive,-1e4),1)).mean()+(torch.logsumexp(scores,0)-torch.logsumexp(scores.masked_fill(~positive,-1e4),0)).mean())

@torch.inference_mode()
def assembly_assess(model,d):
 model.eval();ids=d['dev'];q=embeddings(model,d['query'][ids],'query');labels=sorted(set(d['labels'][ids].tolist()));gallery=[];reference_labels=[]
 for label in labels:
  refs=d['references'][label];refs=torch.cat([torch.rot90(refs,k,(-2,-1)) for k in range(4)]);gallery.append(embeddings(model,refs,'reference'));reference_labels.extend([label]*len(refs))
 reference_labels=torch.tensor(reference_labels);sim=q@torch.cat(gallery).T;scores=torch.stack([sim[:,reference_labels==label].max(1).values for label in labels],1);truth=d['labels'][ids];prediction=torch.tensor(labels)[scores.argmax(1)];positive=torch.stack([scores[i,labels.index(int(label))] for i,label in enumerate(truth)]);negative=torch.stack([scores[i,torch.tensor(labels)!=label].max() for i,label in enumerate(truth)])
 return dict(target_top1=float((prediction==truth).float().mean()),count=len(ids),wrong_cad_auroc=float((positive[:,None]>negative[None,:]).float().mean()))

@torch.inference_mode()
def part_assess(model,data,part_ids,roles,domains,role):
 model.eval();q=[i for i,r in enumerate(roles) if r==role and domains[i]=='photo'];refs=[i for i,r in enumerate(roles) if r==role and domains[i]=='render'];labels=sorted({part_ids[i] for i in q});assert len(labels)>=2 and set(labels)=={part_ids[i] for i in refs};qe=embeddings(model,data[q],'query');re=embeddings(model,data[refs],'reference');sim=qe@re.T;refids=[part_ids[i] for i in refs];score=torch.stack([sim[:,torch.tensor([k==label for k in refids])].max(1).values for label in labels],1);prediction=[labels[i] for i in score.argmax(1).tolist()];correct=np.array([p==part_ids[i] for p,i in zip(prediction,q)]);macro=np.mean([correct[np.array([part_ids[i]==label for i in q])].mean() for label in labels]);positive=np.array([score[j,labels.index(part_ids[i])].item() for j,i in enumerate(q)]);wrong=np.array([score[j,torch.tensor([x!=part_ids[i] for x in labels])].max().item() for j,i in enumerate(q)])
 return dict(count=len(q),gallery_count=len(refs),families=len(labels),top1=int(correct.sum()),accuracy=float(correct.mean()),macro_accuracy=float(macro),positive_minus_wrong=float(np.mean(positive-wrong)))
