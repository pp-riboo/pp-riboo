"""Build label-independent reference choices and frozen early CNN features."""
from common import *
from geometry import rgb,warp,cv2
from matching import object_mask,descriptor,choose_many
from network import EarlyEncoder
import time,shutil

def image_tensor(a):return torch.from_numpy(a.copy()).permute(2,0,1)[None].cuda().float()

@torch.inference_mode()
def main():
    setup();assert torch.cuda.is_available();out=ROOT/'results/lego';out.mkdir(parents=True,exist_ok=True)
    if (out/'prepared.json').exists():raise RuntimeError('Existing prepared experiment preserved')
    start=time.monotonic();prior=R/'pose_v6/results/lego';records=read(prior/'records.json');state=torch.load(prior/'encoder.pt',weights_only=True)['state'];enc=EarlyEncoder(state).cuda().eval().requires_grad_(False)
    arrays=[];descs=[];keys=[];queries=[];sizes=[];maskfacts=[]
    for i,r in enumerate(records):
        assert sha(R/r['path'])==r['sha256'];a,size=rgb(R/r['path']);arrays.append(a);sizes.append(size);mask,mode=object_mask(a);desc=descriptor(a);descs.append(desc)
        early=enc(F.interpolate(image_tensor(a),size=(288,288),mode='bilinear',align_corners=False));key=enc.key(early,torch.from_numpy(mask.copy()).cuda().float()[None,None]);queries.append(early[0].half().cpu());keys.append(key[0].cpu());maskfacts.append({'mode':mode,'fraction':float(mask.mean()),'keypoints':len(desc['points']),'fallback':desc.get('descriptor_fallback',False)})
    keys=torch.stack(keys);references=[];valids=[];counts=[];alignments=[]
    for i,r in enumerate(records):
        choices=[j for j,s in enumerate(records) if s['category']==r['category'] and s['role']=='fit' and j!=i];rank=(keys[i]@keys[choices].T).argsort(descending=True)[:8].tolist();candidates=[choices[j] for j in rank];chosen=choose_many(descs[i],descs,candidates)
        rr=[];vv=[]
        for j,result in chosen:
            registered,valid=warp(arrays[j],result);early=enc(F.interpolate(image_tensor(registered),size=(288,288),mode='bilinear',align_corners=False));rr.append(early[0].half().cpu());vv.append(F.interpolate(torch.from_numpy(valid.copy()).float()[None,None],size=(18,18),mode='nearest')[0])
        count=[1.]*len(rr)+[0.]*(3-len(rr))
        while len(rr)<3:rr.append(torch.zeros_like(rr[0]));vv.append(torch.zeros_like(vv[0]))
        references.append(torch.stack(rr));valids.append(torch.stack(vv));counts.append(torch.tensor(count));alignments.append({'path':r['path'],'success':chosen[0][1]['success'],'mask':maskfacts[i],'candidate_references':[records[j]['path'] for j in candidates],'references':[{'path':records[j]['path'],**a} for j,a in chosen]})
        if i%60==0:print('prepared',i,'accepted',sum(a['success'] for a in alignments),flush=True)
    cache={'query':torch.stack(queries),'reference':torch.stack(references),'valid':torch.stack(valids),'counts':torch.stack(counts)};torch.save(cache,ROOT/'cache/early.pt')
    for name in ['records.json','encoder.pt']:shutil.copyfile(prior/name,out/name)
    dump(out/'alignments.json',alignments);dump(out/'prepared.json',{'records':len(records),'accepted':sum(a['success'] for a in alignments),'seconds':time.monotonic()-start,'cache_sha256':sha(ROOT/'cache/early.pt'),'encoder_sha256':sha(out/'encoder.pt'),'protocol_sha256':sha(ROOT/'protocol.json'),'source_sha256':sha(Path(__file__)),'matching_sha256':sha(ROOT/'matching.py'),'network_sha256':sha(ROOT/'network.py')});print('prepared complete',flush=True)
if __name__=='__main__':main()
