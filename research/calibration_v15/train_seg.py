import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from segment import *
from PIL import ImageDraw
import time

def main():
    setup();assert torch.cuda.is_available();out=ROOT/'results';start=time.monotonic()
    if (out/'seg-started.json').exists():raise RuntimeError('Existing run preserved')
    old=R/'reference_v14';a=read(ROOT/'public/v3-annotations.json');manifest=read(ROOT/'acquisition.json');assert len(manifest['records'])==3000
    prior=torch.load(old/'cache/sdg.pt',weights_only=True);xs=list(prior['images']);ts=list((prior['masks']*255).byte());keys=[f'v2/{i}' for i in prior['ids']];splits=['train' if i%10<8 else 'val' if i%10==8 else 'test' for i in prior['ids']];hashes={r['sha256'] for r in read(old/'acquisition.json')['records']};index={r['id']:r for r in manifest['records']};group={r['id']:[] for r in a['images']};excluded=[]
    for ann in a['annotations']:group[ann['image_id']]+=ann['segmentation']
    for r in sorted(a['images'],key=lambda r:r['id']):
        item=index[r['id']];p=R/item['path'];assert sha(p)==item['sha256']
        if item['sha256'] in hashes:excluded.append(r['id']);continue
        hashes.add(item['sha256']);im=Image.open(p).convert('RGB').resize((256,256));mask=Image.new('L',(r['width'],r['height']));draw=ImageDraw.Draw(mask)
        for poly in group[r['id']]:draw.polygon([(poly[k],poly[k+1]) for k in range(0,len(poly),2)],fill=255)
        xs.append(torch.from_numpy(np.array(im,copy=True)).permute(2,0,1));ts.append(torch.from_numpy(np.array(mask.resize((256,256),Image.Resampling.NEAREST),copy=True))[None]);keys.append(f"v3/{r['id']}");splits.append('train' if r['id']%10<8 else 'val' if r['id']%10==8 else 'test')
    x=torch.stack(xs).cuda();t=torch.stack(ts).cuda().float()/255;train=[i for i,s in enumerate(splits) if s=='train'];val=[i for i,s in enumerate(splits) if s=='val'];test=[i for i,s in enumerate(splits) if s=='test'];torch.save({'images':x.cpu(),'masks':t.cpu().half(),'keys':keys,'splits':splits},ROOT/'cache/sdg.pt');m=Segment().cuda();m.load_state_dict(torch.load(old/'results/segmentation.pt',weights_only=True)['state']);initial=snapshot(m);enc=[p for n,p in m.named_parameters() if not n.startswith(('lateral','decoder'))];dec=[p for n,p in m.named_parameters() if n.startswith(('lateral','decoder'))];opt=torch.optim.AdamW([{'params':enc,'lr':1e-4},{'params':dec,'lr':1e-3}],weight_decay=.001);gen=torch.Generator().manual_seed(SEED);best=None;history=[]
    dump(out/'seg-started.json',{'protocol_sha256':sha(ROOT/'protocol.json'),'source_sha256':sha(Path(__file__)),'initial_checkpoint_sha256':sha(old/'results/segmentation.pt'),'acquisition_sha256':sha(ROOT/'acquisition.json'),'cuda':True,'device':torch.cuda.get_device_name(),'parameters':sum(p.numel() for p in m.parameters()),'train':[keys[i] for i in train],'validation':[keys[i] for i in val],'test':[keys[i] for i in test],'excluded_duplicates':excluded})
    @torch.inference_mode()
    def evaluate(indices):
        m.eval();inter=union=0.
        for j in range(0,len(indices),16):ii=indices[j:j+16];p=m(x[ii].float()).sigmoid()>.5;gt=t[ii]>.5;inter+=float((p&gt).sum());union+=float((p|gt).sum())
        return inter/max(1,union)
    before={src:evaluate([i for i in test if keys[i].startswith(src)]) for src in ['v2','v3']}
    for epoch in range(1,13):
        mode(m);order=torch.tensor(train)[torch.randperm(len(train),generator=gen)];losses=[]
        for j in range(0,len(order),16):
            ii=order[j:j+16];xx=x[ii].float();tt=t[ii];turn=int(torch.randint(0,4,(),generator=gen));xx=xx.rot90(turn,(-2,-1));tt=tt.rot90(turn,(-2,-1))
            if bool(torch.rand((),generator=gen)>.5):xx=xx.flip(-1);tt=tt.flip(-1)
            xx=(xx*(.8+.4*torch.rand(len(ii),1,1,1,generator=gen).cuda())).clamp(0,255);opt.zero_grad(set_to_none=True);loss=segmentation_loss(m(xx),tt);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(float(loss.detach()))
        met=evaluate(val);history.append({'epoch':epoch,'training_loss':float(np.mean(losses)),'validation_iou':met})
        if best is None or met>best:best=met;b={'state':snapshot(m),'epoch':epoch,'validation_iou':met,'parameters':sum(p.numel() for p in m.parameters()),'max_encoder_delta':max(float((p.detach().cpu()-initial[n]).abs().max()) for n,p in m.state_dict().items() if n.startswith(('stem','layer')) and p.is_floating_point()),'can_advance':False}
        print('seg epoch',epoch,'validation IoU',round(met,4),flush=True)
    torch.save(b,out/'segmentation.pt');dump(out/'seg-history.json',history);m.load_state_dict(b['state']);after={src:evaluate([i for i in test if keys[i].startswith(src)]) for src in ['v2','v3']};dump(out/'seg-metrics.json',{'selected_epoch':b['epoch'],'validation_iou':b['validation_iou'],'before_test_iou':before,'after_test_iou':after,'parameters':b['parameters'],'max_encoder_delta':b['max_encoder_delta'],'train':len(train),'val':len(val),'test':len(test),'seconds':round(time.monotonic()-start,2),'purpose':'Synthetic foreground segmentation, not assembly missing labels'});print('SEG TEST',after,flush=True)
if __name__=='__main__':main()
