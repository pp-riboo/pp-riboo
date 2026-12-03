import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from segment import *
from PIL import ImageDraw
import time

def main():
    setup();assert torch.cuda.is_available();out=ROOT/'results';start=time.monotonic()
    if (out/'seg-started.json').exists():raise RuntimeError('Existing segmentation run preserved')
    a=read(ROOT/'public/v2-annotations.json');manifest=read(ROOT/'acquisition.json');assert len(manifest['records'])==1000;group={r['id']:[] for r in a['images']}
    for ann in a['annotations']:group[ann['image_id']]+=ann['segmentation']
    xs=[];ts=[];ids=[]
    for r in sorted(a['images'],key=lambda r:r['id']):
        p=ROOT/'public/images'/r['file_name'];im=Image.open(p).convert('RGB').resize((256,256));mask=Image.new('L',(r['width'],r['height']));draw=ImageDraw.Draw(mask)
        for poly in group[r['id']]:draw.polygon([(poly[k],poly[k+1]) for k in range(0,len(poly),2)],fill=255)
        xs.append(torch.from_numpy(np.array(im,copy=True)).permute(2,0,1));ts.append(torch.from_numpy(np.array(mask.resize((256,256),Image.Resampling.NEAREST),copy=True))[None]);ids.append(r['id'])
    x=torch.stack(xs).cuda();t=torch.stack(ts).cuda().float()/255;train=[i for i,s in enumerate(ids) if s%10<8];val=[i for i,s in enumerate(ids) if s%10==8];test=[i for i,s in enumerate(ids) if s%10==9];torch.save({'images':x.cpu(),'masks':t.cpu().half(),'ids':ids},ROOT/'cache/sdg.pt');m=Segment(True).cuda();initial=snapshot(m);enc=[p for n,p in m.named_parameters() if not(n.startswith('lateral') or n.startswith('decoder'))];dec=[p for n,p in m.named_parameters() if n.startswith('lateral') or n.startswith('decoder')];opt=torch.optim.AdamW([{'params':enc,'lr':1e-4},{'params':dec,'lr':1e-3}],weight_decay=.001);gen=torch.Generator().manual_seed(SEED);best=None;history=[]
    dump(out/'seg-started.json',{'protocol_sha256':sha(ROOT/'seg-protocol.json'),'source_sha256':sha(Path(__file__)),'model_sha256':sha(ROOT/'segment.py'),'annotations_sha256':sha(ROOT/'public/v2-annotations.json'),'acquisition_sha256':sha(ROOT/'acquisition.json'),'cuda':True,'device':torch.cuda.get_device_name(),'parameters':sum(p.numel() for p in m.parameters()),'training_ids':[ids[i] for i in train],'validation_ids':[ids[i] for i in val],'test_ids':[ids[i] for i in test]})
    @torch.inference_mode()
    def evaluate(indices):
        m.eval();inter=union=0.;loss=[]
        for j in range(0,len(indices),16):ii=indices[j:j+16];z=m(x[ii].float());p=z.sigmoid()>.5;gt=t[ii]>.5;inter+=float((p&gt).sum());union+=float((p|gt).sum());loss.append(float(segmentation_loss(z,t[ii])))
        return {'foreground_iou':inter/max(1,union),'loss':float(np.mean(loss))}
    for epoch in range(1,19):
        mode(m);order=torch.tensor(train)[torch.randperm(len(train),generator=gen)];losses=[]
        for j in range(0,len(order),16):
            ii=order[j:j+16];xx=x[ii].float();tt=t[ii];turn=int(torch.randint(0,4,(),generator=gen));xx=xx.rot90(turn,(-2,-1));tt=tt.rot90(turn,(-2,-1))
            if bool(torch.rand((),generator=gen)>.5):xx=xx.flip(-1);tt=tt.flip(-1)
            brightness=.8+.4*torch.rand(len(ii),1,1,1,generator=gen).cuda();xx=(xx*brightness).clamp(0,255);opt.zero_grad(set_to_none=True);loss=segmentation_loss(m(xx),tt);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(float(loss.detach()))
        met=evaluate(val);key=(met['foreground_iou'],-met['loss']);history.append({'epoch':epoch,'training_loss':float(np.mean(losses)),'validation':met})
        if best is None or key>best:best=key;b={'state':snapshot(m),'epoch':epoch,'validation':met,'parameters':sum(p.numel() for p in m.parameters()),'max_encoder_delta':max(float((p.detach().cpu()-initial[n]).abs().max()) for n,p in m.state_dict().items() if n.startswith(('stem','layer')) and p.is_floating_point()),'can_advance':False}
        print('seg epoch',epoch,'validationIoU',round(met['foreground_iou'],4),flush=True)
    torch.save(b,out/'segmentation.pt');dump(out/'seg-history.json',history);m.load_state_dict(b['state']);testmet=evaluate(test);dump(out/'seg-metrics.json',{'selected_epoch':b['epoch'],'validation':b['validation'],'test':testmet,'parameters':b['parameters'],'max_encoder_delta':b['max_encoder_delta'],'seconds':round(time.monotonic()-start,2),'purpose':'Synthetic foreground segmentation, not missing-part detection'});print('SEG TEST',json.dumps(testmet),flush=True)
if __name__=='__main__':main()
