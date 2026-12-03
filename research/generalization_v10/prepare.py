"""Cache frozen prefix features; cache creation is not supervised training."""
from common import *
from network import foundation,prefix
from geometry import rgb,warp,crop_box
import time

def cache_model(m,arrays):
    ps=[];ts=[]
    for i in range(0,len(arrays),8):
        x=torch.stack([torch.from_numpy(a.copy()).permute(2,0,1) for a in arrays[i:i+8]]).float().cuda()
        x=F.interpolate(x,(336,336),mode='bilinear',align_corners=False)
        with torch.inference_mode():
            p=prefix(m,x);t=m.norm(m.blocks[-1](p));ps.append(p.half().cpu());ts.append(t.half().cpu())
    return torch.cat(ps),torch.cat(ts)

def main():
    setup();assert torch.cuda.is_available();start=time.monotonic();out=ROOT/'cache';out.mkdir(exist_ok=True)
    if (out/'prepared.json').exists():raise RuntimeError('Existing preparation preserved')
    m=foundation().cuda();records=read(R/'pose_v6/results/lego/records.json');aligns=read(R/'pose_v6/results/lego/alignments.json')
    assert [r['path'] for r in records]==[r['path'] for r in aligns]
    arrays=[];refs=[];valid=[];masks=[];full=[];sizes=[]
    for r,a in zip(records,aligns):
        assert sha(R/r['path'])==r['sha256']
        x,size=rgb(R/r['path']);ref,_=rgb(R/a['reference']);ref,v=warp(ref,a)
        arrays.append(x);refs.append(ref);valid.append(torch.from_numpy(v.copy()).float()[None]);sizes.append(list(size))
        if r['mask']:
            assert sha(R/r['mask'])==r['mask_sha256']
            with Image.open(R/r['mask']) as im:
                im=im.convert('L');full.append(torch.from_numpy(np.array(im.resize((96,96),Image.Resampling.NEAREST),copy=True)).float()[None]/255)
                masks.append(torch.from_numpy(np.array(im.crop(crop_box(size)).resize((24,24),Image.Resampling.NEAREST),copy=True)).float()[None]/255)
        else:full.append(torch.zeros(1,96,96));masks.append(torch.zeros(1,24,24))
    q,qt=cache_model(m,arrays);print('LEGO query prefix cached',flush=True)
    r,rt=cache_model(m,refs)
    torch.save({'q':q,'r':r,'qt':qt,'rt':rt,'valid':F.interpolate(torch.stack(valid),(24,24),mode='nearest'),'mask':torch.stack(masks),'full_mask':torch.stack(full),'sizes':sizes},out/'lego.pt')
    dump(out/'lego-records.json',records);dump(out/'alignments.json',aligns)
    print('LEGO reference prefix cached',flush=True)
    split=read(R/'results/progress-baseline/split.json');rows=split['records'];arr=[]
    hashes={s:set() for s in ['train','val','test']}
    for r in rows:
        assert sha(R/r['path'])==r['sha256'];hashes[r['split']].add(r['sha256'])
        with Image.open(R/r['path']) as im:arr.append(np.array(ImageOps.exif_transpose(im).convert('RGB').resize((336,336),Image.Resampling.BILINEAR),copy=True))
    assert not(hashes['train']&hashes['val'] or hashes['train']&hashes['test'] or hashes['val']&hashes['test'])
    q,t=cache_model(m,arr);torch.save({'q':q,'qt':t},out/'origami.pt');dump(out/'origami-records.json',rows)
    dump(out/'prepared.json',{'seconds':round(time.monotonic()-start,2),'device':torch.cuda.get_device_name(),'torch':torch.__version__,'foundation_sha256':sha(ROOT/'weights/dinov2_vits14_reg4_pretrain.pth'),'lego_count':len(records),'origami_count':len(rows),'protocol_sha256':sha(ROOT/'protocol.json'),'cache_hashes':{n:sha(out/n) for n in ['lego.pt','origami.pt']}})
    print('PREPARED',flush=True)

if __name__=='__main__':main()
