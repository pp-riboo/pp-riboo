"""Frozen-prefix caches in memory-mapped project files; no supervised target information in matching."""
from common import *
from network import backbone,early
from matching import tensor,choose
from geometry import rgb,descriptor,align,warp,crop_box
import time

def spread(items,n):
    items=sorted(items,key=lambda r:int(Path(r['path']).stem.replace('_mask','')))
    return [items[i] for i in np.linspace(0,len(items)-1,min(n,len(items))).round().astype(int)]

def main():
    setup();start=time.monotonic();out=ROOT/'cache';out.mkdir(exist_ok=True)
    if (out/'prepared.json').exists():raise RuntimeError('Existing cache preserved')
    original=read(R/'pose_v6/results/lego/records.json');oldalign=read(R/'pose_v6/results/lego/alignments.json');rows=[{**r,'domain':'real'} for r in original]
    acq=read(ROOT/'acquisition.json');byfile={r['zip_member']:r for r in acq['records']}
    for cat in acq['categories']:
        normals=spread([r for r in acq['records'] if r['category']==cat and '/train/good/' in r['path']],24)
        errors=spread([r for r in acq['records'] if r['category']==cat and '/test/Missing/' in r['path']],40)
        for r in normals+errors:
            missing='/test/Missing/' in r['path'];mask=byfile[r['zip_member'].replace('/test/','/ground_truth/').replace('.png','_mask.png')] if missing else None
            rows.append({'path':r['path'],'category':cat,'role':'source','label':int(missing),'mask':mask['path'] if mask else None,'sha256':r['sha256'],'mask_sha256':mask['sha256'] if mask else None,'domain':'synthetic','mask_fraction':None})
    dump(out/'records.json',rows);N=len(rows);b=backbone().cuda().requires_grad_(False);arrays=[];sizes=[];descs=[];keys=[];q=np.lib.format.open_memmap(out/'query.npy',mode='w+',dtype='float16',shape=(N,64,96,96))
    masks=[];full=[]
    for i,r in enumerate(rows):
        assert sha(R/r['path'])==r['sha256'];a,size=rgb(R/r['path']);arrays.append(a);sizes.append(size);descs.append(descriptor(a))
        with torch.inference_mode():
            x=early(b,tensor(a));q[i]=x[0].half().cpu().numpy();key=F.normalize(b.layer3(b.layer2(x)).mean((2,3)),dim=1);keys.append(key[0].cpu())
        if r['mask']:
            assert sha(R/r['mask'])==r['mask_sha256']
            with Image.open(R/r['mask']) as im:
                im=im.convert('L');f=np.array(im.resize((96,96),Image.Resampling.NEAREST),copy=True)>127;full.append(torch.from_numpy(f)[None]);small=np.array(im.crop(crop_box(size)).resize((384,384),Image.Resampling.NEAREST),copy=True)>127
                masks.append(F.max_pool2d(torch.from_numpy(small).float()[None,None],4)[0]);r['mask_fraction']=float(f.mean())
        else:full.append(torch.zeros(1,96,96,dtype=torch.bool));masks.append(torch.zeros(1,96,96));r['mask_fraction']=0.
    q.flush();keys=torch.stack(keys);ref0=np.lib.format.open_memmap(out/'anchor.npy',mode='w+',dtype='float16',shape=q.shape);ref1=np.lib.format.open_memmap(out/'matched.npy',mode='w+',dtype='float16',shape=q.shape);colors=[];valids=[];alignment=[];by={r['path']:i for i,r in enumerate(rows)}
    for i,r in enumerate(rows):
        query=torch.from_numpy(q[i].copy())[None].cuda().float()
        if i<len(original):
            anchor=oldalign[i];cids=[by[p] for p in anchor['candidate_references']];anchorid=by[anchor['reference']]
        else:
            choices=[j for j,s in enumerate(rows) if s['category']==r['category'] and s['domain']=='synthetic' and s['label']==0 and j!=i];ix=(keys[i]@keys[choices].T).argsort(descending=True)[:8].tolist();cids=[choices[j] for j in ix];trials=[(j,align(descs[i],descs[j])) for j in cids];accepted=[t for t in trials if t[1]['success']];anchorid,anchor=max(accepted,key=lambda t:t[1]['quality']) if accepted else trials[0]
        ar,v=warp(arrays[anchorid],anchor)
        with torch.inference_mode():ax=early(b,tensor(ar)).half().cpu();col=F.interpolate(torch.cat((tensor(arrays[i]),tensor(ar)),1)/255,(96,96),mode='bilinear',align_corners=False).half().cpu()
        va=F.interpolate(torch.from_numpy(v.copy()).float()[None,None],(96,96),mode='nearest');ref0[i]=ax[0].numpy();trials=[(rows[j]['path'],arrays[j],anchor if j==anchorid else align(descs[i],descs[j])) for j in dict.fromkeys([anchorid]+cids)];best=choose(b,query,arrays[i],trials)
        if best is None:ref1[i]=ref0[i];co1=col;va1=va;chosenpath=rows[anchorid]['path'];score=None;newsuccess=False
        else:score,chosenpath,x,rc,va1,registration=best;ref1[i]=x[0].numpy();co1=torch.cat((col[:,:3],rc),1);newsuccess=True
        colors.append(torch.stack((col[0],co1[0])));valids.append(torch.stack((va[0],va1[0])));alignment.append({'path':r['path'],'anchor_reference':rows[anchorid]['path'],'matched_reference':chosenpath,'original_success':anchor['success'],'matched_success':newsuccess,'matching_cost':score,'changed_reference':chosenpath!=rows[anchorid]['path']})
        if i%150==0:print('prepared matches',i,'/',N,flush=True)
    ref0.flush();ref1.flush();torch.save({'color':torch.stack(colors),'valid':torch.stack(valids),'mask':torch.stack(masks),'full_mask':torch.stack(full),'sizes':sizes},out/'targets.pt');dump(out/'records.json',rows);dump(out/'alignments.json',alignment)
    dump(out/'prepared.json',{'seconds':round(time.monotonic()-start,2),'records':N,'real_records':len(original),'synthetic_selected':N-len(original),'protocol_sha256':sha(ROOT/'protocol.json'),'source_sha256':{p.name:sha(p) for p in ROOT.glob('*.py')},'changed_real_references':sum(a['changed_reference'] for a in alignment[:len(original)]),'cache_hashes':{n:sha(out/n) for n in ['query.npy','anchor.npy','matched.npy','targets.pt']}});print('PREPARED',N,flush=True)
if __name__=='__main__':main()
