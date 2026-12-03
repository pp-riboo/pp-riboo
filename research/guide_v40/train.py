"""Actual CUDA fine-tuning on authored/rendered errors. Test labels used only after freeze."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
from pathlib import Path
import json,time,hashlib,random
import numpy as np,torch
from PIL import Image
from torchvision.models import mobilenet_v3_small
from model import Net,LABELS
AREA=Path(__file__).resolve().parent;ROOT=AREA.parents[1];OUT=AREA/'results';OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def load(split,records,keys):
    xs=[];ys=[];ms=[];ks=[];ids=[];hidden=0
    for r in records:
        if r['split']!=split:continue
        a=np.array(Image.open(AREA/r['image']).convert('RGB'));b=np.array(Image.open(AREA/r['normal']).convert('RGB'))
        mask=(np.abs(a.astype(float)-b.astype(float)).max(2)>15).astype('float32')
        if r['kind']!='normal' and mask.mean()<.001:hidden+=1;continue
        xs.append(torch.from_numpy(a.copy()).permute(2,0,1));ys.append(LABELS.index(r['kind']));ks.append(keys.index(r['model_key']));ids.append(r['id']);ms.append(torch.nn.functional.adaptive_max_pool2d(torch.from_numpy(mask)[None],(7,7)))
    return dict(x=torch.stack(xs),y=torch.tensor(ys),mask=torch.stack(ms),context=torch.tensor(ks),ids=ids,hidden=hidden)
def image(x,aug=False):
    x=x.cuda().float()/255
    if aug:x=(x*(.7+.6*torch.rand(len(x),1,1,1,device='cuda'))+torch.randn_like(x)*.012).clamp(0,1)
    return (x-torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None])/torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
@torch.no_grad()
def evaluate(m,d):
    m.eval();p=[];fs=[]
    for ids in torch.arange(len(d['y'])).split(64):
        a,_,f=m(image(d['x'][ids]),d['context'][ids].cuda());p.append(a.softmax(1).cpu());fs.append(f.cpu())
    p=torch.cat(p);pred=p.argmax(1);conf=torch.zeros(len(LABELS),len(LABELS),dtype=torch.int64)
    for a,b in zip(d['y'],pred):conf[a,b]+=1
    recall=[float(conf[i,i]/conf[i].sum()) if conf[i].sum() else None for i in range(len(LABELS))]
    fp=float((pred[d['y']==0]!=0).float().mean());return dict(macro_recall=float(np.mean([r for r in recall if r is not None])),normal_false_alarm=fp,recall=dict(zip(LABELS,recall)),confusion=conf.tolist(),count=len(pred)),p,torch.cat(fs)
def main():
    assert torch.cuda.is_available() and not (OUT/'frozen.json').exists();torch.manual_seed(4001);np.random.seed(4001)
    records=read(AREA/'records.json')['records'];keys=sorted({r['model_key'] for r in records});tr=load('train',records,keys);dv=load('dev',records,keys)
    m=Net(len(keys)).cuda();parent=ROOT/'research/guide_v39/results/model.pt';old=torch.load(parent,weights_only=True);state=m.state_dict()
    for k,v in old['state'].items():
        if k!='context.weight':state[k]=v
    for i,key in enumerate(old['keys']):state['context.weight'][keys.index(key)]=old['state']['context.weight'][i]
    m.load_state_dict(state)
    initial={k:v.cpu().clone() for k,v in m.state_dict().items()};before,_,_=evaluate(m,dv);write('before.json',before)
    opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=.001);counts=torch.bincount(tr['y'],minlength=len(LABELS)).float();weights=1/counts[tr['y']].clamp_min(1);weights[tr['y']==0]*=3;best=-1;history=[];steps=0;start=time.monotonic()
    for epoch in range(1,33):
        m.train()
        # Preserve pretrained batch statistics; parameters and affine weights still train.
        for module in m.modules():
            if isinstance(module,torch.nn.BatchNorm2d):module.eval()
        losses=[]
        for ids in torch.multinomial(weights,len(tr['y']),replacement=True).split(48):
            out,mask,_=m(image(tr['x'][ids],True),tr['context'][ids].cuda());target=tr['mask'][ids].cuda();px=torch.nn.functional.binary_cross_entropy_with_logits(mask,target,reduction='none')
            pos=(px*target).sum()/target.sum().clamp_min(1);neg=(px*(1-target)).mean();loss=torch.nn.functional.cross_entropy(out,tr['y'][ids].cuda())+.18*(pos+neg)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();losses.append(float(loss.detach()));steps+=1
        metric,_,_=evaluate(m,dv);score=metric['macro_recall']-.5*metric['normal_false_alarm'];history.append(dict(epoch=epoch,loss=float(np.mean(losses)),development=metric));print('EPOCH',epoch,round(metric['macro_recall'],4),round(metric['normal_false_alarm'],4),flush=True)
        if score>best:best=score;torch.save(dict(state={k:v.cpu().clone() for k,v in m.state_dict().items()},epoch=epoch,keys=keys,labels=LABELS),OUT/'model.pt')
        write('history.json',history)
    ck=torch.load(OUT/'model.pt',weights_only=True);m.load_state_dict(ck['state']);dev,p,features=evaluate(m,dv)
    # OOD similarity floor is a development heuristic, not a probability or real approval.
    train_metric,tp,tf=evaluate(m,tr);bank={}
    for i,key in enumerate(keys):
        ix=torch.where((tr['context']==i)&(tr['y']==0))[0];bank[key]=dict(features=torch.nn.functional.normalize(tf[ix],dim=1),images=[next(r['image'] for r in records if r['id']==tr['ids'][j]) for j in ix.tolist()])
    torch.save(bank,OUT/'normal-bank.pt')
    proof=dict(device=torch.cuda.get_device_name(),trainable_parameters=sum(x.numel() for x in m.parameters()),backbone_finetuned=True,optimizer_steps=steps,changed_tensors=sum(v.is_floating_point() and not torch.equal(v,initial[k]) for k,v in ck['state'].items()),train_images=len(tr['y']),development_images=len(dv['y']),train_hidden_excluded=tr['hidden'],dev_hidden_excluded=dv['hidden'],optimization_seconds=round(time.monotonic()-start,2),personal_data=False,parent_model_sha256=sha(parent),parent_version="v39",inherited_contexts=len(old["keys"]))
    write('training-proof.json',proof);write('frozen.json',dict(model_sha256=sha(OUT/'model.pt'),bank_sha256=sha(OUT/'normal-bank.pt'),records_sha256=sha(AREA/'records.json'),train_source_sha256=sha(Path(__file__)),model_source_sha256=sha(AREA/'model.py'),selected_epoch=ck['epoch'],development=dev,confidence_min=.65,similarity_min=.7,training_domain='synthetic_render_only',real_approval=False))
    # First and only look at held-out render views, after model and settings are frozen.
    te=load('test',records,keys);metric,_,_=evaluate(m,te);metric.update(hidden_excluded=te['hidden'],scope='new_render_views_of_same_models_not_real_photos',test_used_for_selection=False);write('test.json',metric)
    print('TRAINED',proof,flush=True);print('TEST',metric,flush=True)
if __name__=='__main__':main()
