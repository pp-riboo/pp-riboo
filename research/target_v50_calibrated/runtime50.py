"""Standalone learned candidate-quality ranking; no v47/v49 fallback."""
from common_calibrated50 import *


class ProposalMatcher50:
    def __init__(self):
        lock=read(HERE/'frozen.json');assert sha(HERE/'model.pt')==lock['model_sha256'];assert sha(SHARED)==lock['shared_proposal_sha256']
        for n,d in lock['sources'].items():assert sha(HERE/n)==d
        self.regions=runtime49.old.load_selected()[0];self.reference=query_parent();self.model=query_parent();ck=torch.load(HERE/'model.pt',weights_only=True,map_location='cpu');self.model.load_state_dict(ck['state']);self.model.eval().requires_grad_(False)
        self.head=QualityHead().cuda().eval();self.head.load_state_dict(ck['head']);self.head.requires_grad_(False);self.generator=shared.ProposalGenerator(use_sam=True);self.banks={};self.policy=lock['policy']
    @torch.inference_mode()
    def bank(self,key,paths):
        if key not in self.banks:self.banks[key]=reference_bank(self.reference,paths)
    @torch.inference_mode()
    def analyze(self,native,baseprops,prob,key):
        proposals=self.generator.generate(native,prob,baseprops);h,w=native.shape[:2]
        if proposals:
            arrays=torch.stack([tensor(context_crop(native,np.asarray(p['box'])*np.array([w,h,w,h])/256)) for p in proposals]);zz=[];tt=[]
            for b in arrays.split(32):
                z,t=self.model.encode(b.cuda().float(),'query',True);zz.append(z);tt.append(t)
            logits=self.head(pair_features(torch.cat(zz),torch.cat(tt),self.banks[key],geom(proposals,prob).cuda()));scores=logits.sigmoid().cpu().tolist()
        else:scores=[]
        return dict(proposals=proposals,scores=scores,index=selected_index(scores,self.policy['gate']),score_semantics='standalone sigmoid candidate bbox quality; no fallback')
