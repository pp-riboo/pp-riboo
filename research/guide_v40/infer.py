"""Local-only visual retrieval and synthetic-trained folding/assembly hints."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
from pathlib import Path
import json,argparse,hashlib,re
import numpy as np,torch
from PIL import Image
from torchvision.models import mobilenet_v3_small
from model import Net,LABELS
AREA=Path(__file__).resolve().parent;ROOT=AREA.parents[1];OUT=AREA/'results';torch.set_num_threads(2)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tensor(im):
    a=np.array(im.convert('RGB').resize((224,224)),dtype='float32')/255
    return (torch.from_numpy(a).permute(2,0,1)-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
@torch.no_grad()
def gallery(query):
    catalog=read(ROOT/'unity/Assets/Yaneodo/Resources/catalog39.json')['items']
    # Offline OCR: retain only product-number candidates, never arbitrary recognized text.
    try:
        from rapidocr_onnxruntime import RapidOCR
        rows,_=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)(np.array(query.convert('RGB'))[:,:,::-1])
        numbers=sorted({n for row in rows or [] if float(row[2])>.85 for n in re.findall(r'(?<!\d)\d{4,7}(?!\d)',row[1])})
    except (ImportError,RuntimeError):numbers=[]
    found=[x for x in catalog if x['product_number'] and x['product_number'] in numbers]
    if len(found)==1:
        item=found[0];return dict(source='local_product_number_ocr',status='number_match',product_number=item['product_number'],items=[dict(id=item['id'],title=item['title'],score=0)],can_advance=False,scope='registered_catalog_only',scores_are_probabilities=False)
    if not found and len(numbers)==1:return dict(source='local_product_number_ocr',status='number_unregistered',product_number=numbers[0],items=[],can_advance=False,scope='registered_catalog_only',scores_are_probabilities=False)
    ck=ROOT/'research/torch-cache/checkpoints/mobilenet_v3_small-047dcff4.pth';m=mobilenet_v3_small(weights=None);m.load_state_dict(torch.load(ck,weights_only=True));m=m.features.cuda().eval()
    catalog=read(ROOT/'unity/Assets/Yaneodo/Resources/catalog39.json')['items'];records=read(AREA/'records.json')['records'];signature=sha(ck)+sha(AREA/'records.json')+sha(ROOT/'unity/Assets/Yaneodo/Resources/catalog39.json');path=OUT/'search-bank.pt'
    bank=torch.load(path,weights_only=True) if path.exists() else None
    if bank is None or bank['signature']!=signature:
        images=[];ids=[]
        for item in catalog:
            images.append(ROOT/'unity/Assets/Yaneodo/Resources'/(item['cover']+'.png'));ids.append(item['id'])
            for r in records:
                if r['guide_id']==item['id'] and r['split']=='train' and r['kind']=='normal':images.append(AREA/r['image']);ids.append(item['id'])
        fs=[]
        for start in range(0,len(images),48):
            batch=torch.stack([tensor(Image.open(p)) for p in images[start:start+48]]).cuda();fs.append(torch.nn.functional.normalize(m(batch).mean((2,3)),dim=1).cpu())
        bank=dict(signature=signature,features=torch.cat(fs),ids=ids);torch.save(bank,path)
    q=torch.nn.functional.normalize(m(tensor(query)[None].cuda()).mean((2,3)),dim=1).cpu();s=(q@bank['features'].T)[0];items=[]
    for item in catalog:
        values=s[[i for i,g in enumerate(bank['ids']) if g==item['id']]];score=float(values.topk(min(3,len(values))).values.mean());items.append(dict(id=item['id'],title=item['title'],score=score))
    items.sort(key=lambda x:x['score'],reverse=True);return dict(source='visual_retrieval',status='candidates' if items[0]['score']>.75 else 'uncertain',items=items[:3],can_advance=False,scope='registered_catalog_only',scores_are_probabilities=False)
@torch.no_grad()
def assist(query,key):
    lock=read(OUT/'frozen.json')
    assert sha(OUT/'model.pt')==lock['model_sha256'] and sha(AREA/'model.py')==lock['model_source_sha256'] and sha(OUT/'normal-bank.pt')==lock['bank_sha256']
    ck=torch.load(OUT/'model.pt',weights_only=True);assert key in ck['keys'];m=Net(len(ck['keys'])).cuda().eval();m.load_state_dict(ck['state']);out,mask,f=m(tensor(query)[None].cuda(),torch.tensor([ck['keys'].index(key)],device='cuda'));p=out.softmax(1)[0].cpu();index=int(p.argmax());confidence=float(p[index]);bank=torch.load(OUT/'normal-bank.pt',weights_only=True)[key];similarity=float((torch.nn.functional.normalize(f.cpu(),dim=1)@bank['features'].T).max())
    category=LABELS[index] if confidence>=lock['confidence_min'] and similarity>=lock['similarity_min'] else 'uncertain'
    allowed={'normal','underfold','wrong_crease','wrong_direction'} if key.startswith('paper-') else {'normal','missing','wrong_position','wrong_orientation'}
    if category not in allowed:category='uncertain'
    tips={'normal':'안내 모양과 비슷해요. 겹친 면과 모서리를 한 번 더 확인해 주세요.','missing':'빠진 부품이 있는지 안내 그림과 비교해 주세요.','wrong_position':'부품이 끼워진 위치를 확인해 주세요.','wrong_orientation':'부품의 앞뒤와 방향을 확인해 주세요.','underfold':'덜 접힌 면이 있는지 확인해 주세요. 모서리를 맞춰 끝까지 접어요.','wrong_crease':'접는 선의 위치를 확인해 주세요. 펼친 뒤 안내 선에 맞춰 다시 접어요.','wrong_direction':'반대쪽으로 접힌 면이 있는지 확인해 주세요.','uncertain':'사진만으로 확실히 확인하기 어려워요. 작품을 정면에서 다시 찍어 주세요.'}
    heat=mask[0,0].sigmoid().cpu().numpy();yy,xx=np.where(heat>.6);bbox=None
    if category not in ('normal','uncertain') and len(xx):bbox=dict(x=float(xx.min()/7),y=float(yy.min()/7),width=float((xx.max()-xx.min()+1)/7),height=float((yy.max()-yy.min()+1)/7))
    return dict(source='model',model_version='guide-v40',model_key=key,category=category,reason=tips[category],confidence=confidence,similarity=similarity,bbox=bbox,can_advance=False,real_photo_validated=False,training_domain='synthetic_render_only',part_id=None)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['search','assist']);p.add_argument('--image',type=Path,required=True);p.add_argument('--key',default='');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with Image.open(a.image) as im:result=gallery(im) if a.mode=='search' else assist(im,a.key)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k in ['source','status','category','model_key','can_advance']}))
