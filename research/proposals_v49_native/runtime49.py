"""Bounded expanded proposals + context CNN, retaining the v47 fallback."""
from common49 import *
from proposals49 import ProposalGenerator,SHARED_SOURCE_PATH,SHARED_SOURCE_SHA256,verify_shared_source
sys.path.insert(0,str(RESEARCH/'vision_v46_eval'))
import runtime46 as old


def choose_context(base_scores, context_scores, policy):
    b=np.asarray(base_scores);s=np.asarray(context_scores)
    bi=int(b.argmax()) if len(b) else None
    baseline=bi if bi is not None and b[bi]>=.5030017197132111 else None
    i=int(s.argmax()) if len(s) else None
    reference=float(b.max()) if len(b) else -1.
    use=i is not None and s[i]>=policy['gate'] and s[i]>=reference+policy['margin']
    return baseline, i if use else baseline


class ProposalMatcher49:
    def __init__(self,load_policy=True):
        verify_shared_source()
        cnn_lock=read(V49/'cnn-frozen.json')
        for name,digest in cnn_lock['sources'].items():assert sha(V49/name)==digest
        old_model=old.CorrectedMatching();self.regions=old_model.regions
        self.parent=load_parent();self.context=load_context();self.parent.requires_grad_(False);self.context.requires_grad_(False)
        self.generator=ProposalGenerator(use_sam=True);self.banks={}
        self.policy=None
        if load_policy:
            lock=read(V49/'frozen.json')
            assert sha(V49/'cnn-frozen.json')==lock['cnn_freeze_sha256']
            for name,digest in lock['sources'].items():assert sha(V49/name)==digest
            assert lock['shared_proposal_path']==SHARED_SOURCE_PATH
            assert lock['shared_proposal_sha256']==verify_shared_source()
            self.policy=lock['policy']

    @torch.inference_mode()
    def bank(self,key,paths):
        if key in self.banks:return
        images=[]
        for path in paths:
            rgb=np.array(Image.open(path).convert('RGB'));a,_=old.crop(rgb,rgb.min(2)<225)
            for k in range(4):images.append(torch.rot90(tensor(a),k,(1,2)))
        images=torch.stack(images)
        self.banks[key]={name:torch.cat([model(x.cuda().float(),'reference') for x in images.split(32)])
                         for name,model in [('parent',self.parent),('context',self.context)]}

    @torch.inference_mode()
    def analyze(self,native,baseprops,prob,key):
        h,w=native.shape[:2]
        if baseprops:
            arrays=[tensor(old.crop(native,cv2.resize(p['mask'].astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)>0)[0]) for p in baseprops]
            q=torch.cat([self.parent(x.cuda().float(),'query') for x in torch.stack(arrays).split(32)])
            baseline=(q@self.banks[key]['parent'].T).topk(3,dim=1).values.mean(1).cpu().tolist()
        else:baseline=[]
        proposals=self.generator.generate(native,prob,baseprops)
        if proposals:
            scale=np.array([w,h,w,h])/256
            arrays=torch.stack([tensor(context_crop(native,np.asarray(p['box'])*scale)) for p in proposals])
            q=torch.cat([self.context(x.cuda().float(),'query') for x in arrays.split(32)])
            scores=(q@self.banks[key]['context'].T).topk(3,dim=1).values.mean(1).cpu().tolist()
            # Control: same boxes/context, unchanged parent CNN. Used for development ablation.
            q0=torch.cat([self.parent(x.cuda().float(),'query') for x in arrays.split(32)])
            parent_context=(q0@self.banks[key]['parent'].T).topk(3,dim=1).values.mean(1).cpu().tolist()
        else:scores=[];parent_context=[]
        bi,chosen=choose_context(baseline,scores,self.policy or dict(gate=2.,margin=2.))
        return dict(proposals=proposals,baseline_scores=baseline,scores=scores,parent_context_scores=parent_context,
                    baseline_index=bi,index=chosen,raw_candidate_count=len(proposals))
