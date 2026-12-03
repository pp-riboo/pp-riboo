import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from segment import *
import time

def recolor(x,t,gen,stress=False):
    n=len(x);gray=x.mean(1,keepdim=True)/255.;color=torch.rand(n,3,1,1,generator=gen);choice=torch.randint(0,3,(n,),generator=gen)
    for i in range(n):
        if choice[i]==0:color[i]=.03+.15*color[i].mean()
        elif choice[i]==1:color[i]=.2+.6*color[i].mean()
    if stress:
        for i in range(n):color[i]=.10 if i%2==0 else .45
    shade=(.35+.9*gray).clamp(.2,1.25);object_rgb=(color.cuda()*shade*255).clamp(0,255);use=torch.ones(n,1,1,1).cuda() if stress else (torch.rand(n,1,1,1,generator=gen)<.5).float().cuda();mask=t*use;bg_gain=1. if stress else (.75+.5*torch.rand(n,1,1,1,generator=gen).cuda());return (x*(1-mask)*bg_gain+object_rgb*mask).clamp(0,255)

def main():
    setup();assert torch.cuda.is_available();out=ROOT/'results';start=time.monotonic()
    if (out/'seg-started.json').exists():raise RuntimeError('Existing run preserved')
    prior=R/'calibration_v15';data=torch.load(prior/'cache/sdg.pt',weights_only=True);x=data['images'].cuda();t=data['masks'].cuda().float();train=[i for i,s in enumerate(data['splits']) if s=='train'];val=[i for i,s in enumerate(data['splits']) if s=='val'];test=[i for i,s in enumerate(data['splits']) if s=='test'];m=Segment().cuda();m.load_state_dict(torch.load(prior/'results/segmentation.pt',weights_only=True)['state']);initial=snapshot(m);enc=[p for n,p in m.named_parameters() if not n.startswith(('lateral','decoder'))];dec=[p for n,p in m.named_parameters() if n.startswith(('lateral','decoder'))];opt=torch.optim.AdamW([{'params':enc,'lr':5e-5},{'params':dec,'lr':3e-4}],weight_decay=.001);gen=torch.Generator().manual_seed(SEED);best=None;history=[]
    dump(out/'seg-started.json',{'protocol_sha256':sha(ROOT/'protocol.json'),'source_sha256':sha(Path(__file__)),'initial_checkpoint_sha256':sha(prior/'results/segmentation.pt'),'data_cache_sha256':sha(prior/'cache/sdg.pt'),'cuda':True,'device':torch.cuda.get_device_name(),'parameters':sum(p.numel() for p in m.parameters()),'train':[data['keys'][i] for i in train],'validation':[data['keys'][i] for i in val],'test':[data['keys'][i] for i in test]})
    @torch.inference_mode()
    def evaluate(ids,stress=False):
        m.eval();inter=union=0.;g=torch.Generator().manual_seed(1600)
        for j in range(0,len(ids),16):
            ii=ids[j:j+16];xx=x[ii].float();xx=recolor(xx,t[ii],g,True) if stress else xx;p=m(xx).sigmoid()>.5;gt=t[ii]>.5;inter+=float((p&gt).sum());union+=float((p|gt).sum())
        return inter/max(1,union)
    before={'clean':evaluate(test),'stress':evaluate(test,True)}
    for epoch in range(1,13):
        mode(m);order=torch.tensor(train)[torch.randperm(len(train),generator=gen)];losses=[]
        for j in range(0,len(order),16):
            ii=order[j:j+16];xx=x[ii].float();tt=t[ii];turn=int(torch.randint(0,4,(),generator=gen));xx=xx.rot90(turn,(-2,-1));tt=tt.rot90(turn,(-2,-1))
            if bool(torch.rand((),generator=gen)>.5):xx=xx.flip(-1);tt=tt.flip(-1)
            xx=recolor(xx,tt,gen);opt.zero_grad(set_to_none=True);loss=segmentation_loss(m(xx),tt);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(float(loss.detach()))
        clean=evaluate(val);stress=evaluate(val,True);score=(clean+stress)/2;history.append({'epoch':epoch,'training_loss':float(np.mean(losses)),'validation_clean':clean,'validation_stress':stress,'selection_score':score})
        if best is None or score>best:best=score;b={'state':snapshot(m),'epoch':epoch,'selection_score':score,'parameters':sum(p.numel() for p in m.parameters()),'max_encoder_delta':max(float((p.detach().cpu()-initial[n]).abs().max()) for n,p in m.state_dict().items() if n.startswith(('stem','layer')) and p.is_floating_point()),'can_advance':False}
        print('seg',epoch,round(clean,4),round(stress,4),flush=True)
    torch.save(b,out/'segmentation.pt');dump(out/'seg-history.json',history);m.load_state_dict(b['state']);after={'clean':evaluate(test),'stress':evaluate(test,True)};dump(out/'seg-metrics.json',{'before_test_iou':before,'after_test_iou':after,'selected_epoch':b['epoch'],'parameters':b['parameters'],'max_encoder_delta':b['max_encoder_delta'],'train':len(train),'val':len(val),'test':len(test),'seconds':round(time.monotonic()-start,2),'purpose':'Synthetic foreground segmentation and recolor stress; not real missing detection'});print('SEG TEST',before,after,flush=True)
if __name__=='__main__':main()
