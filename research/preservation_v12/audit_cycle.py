"""Post-training signal audit on identical error pixels; never used for selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *
from cycle import correct

def main():
    setup();prior=R/'correspondence_v11/cache';rows=read(ROOT/'cache/records.json');t=torch.load(prior/'targets.pt',weights_only=True);q=np.load(prior/'query.npy',mmap_mode='r');a=np.load(prior/'anchor.npy',mmap_mode='r');m=np.load(prior/'matched.npy',mmap_mode='r');stats={}
    for cat in sorted({r['category'] for r in rows if r['domain']=='real'}):
        pixels=old_lost=new_lost=high_moved=0;oldsum=newsum=anchorsum=0.
        for i,r in enumerate(rows):
            if r['category']!=cat or not r['label'] or r['domain']!='real':continue
            qq=torch.from_numpy(q[i].copy())[None].cuda().float();aa=torch.from_numpy(a[i].copy())[None].cuda().float();mm=torch.from_numpy(m[i].copy())[None].cuda().float();valid=t['valid'][i:i+1,0].cuda();updated,_,moved,point=correct(qq,aa,t['color'][i:i+1,0,3:].cuda().float(),valid);qn=F.normalize(qq,dim=1);original=(1-(qn*F.normalize(aa,dim=1)).sum(1))[0];old=(1-(qn*F.normalize(mm,dim=1)).sum(1))[0];new=(1-(qn*F.normalize(updated,dim=1)).sum(1))[0];mask=t['mask'][i,0].bool().cuda()&(valid[0,0]>.5)&(t['valid'][i,1,0].cuda()>.5);pixels+=int(mask.sum());old_lost+=int(((old<.8*original)&mask).sum());new_lost+=int(((new<.8*original)&mask).sum());anchorsum+=float(original[mask].sum());oldsum+=float(old[mask].sum());newsum+=float(new[mask].sum());high_moved+=int((moved&(point>=.25)).sum())
        stats[cat]={'common_error_pixels':pixels,'v11_suppressed20_pixels':old_lost,'cycle_suppressed20_pixels':new_lost,'v11_suppressed20_fraction':old_lost/max(1,pixels),'cycle_suppressed20_fraction':new_lost/max(1,pixels),'anchor_error_cosine_mean':anchorsum/max(1,pixels),'v11_error_cosine_mean':oldsum/max(1,pixels),'cycle_error_cosine_mean':newsum/max(1,pixels),'high_residual_pixels_moved':high_moved}
    dump(ROOT/'results/common-pixel-audit.json',{'posthoc_diagnostic':True,'comparison_mask':'same GT error pixels in original AND v11 matched valid overlap','by_category':stats});print(json.dumps(stats['Pig']),flush=True)
if __name__=='__main__':main()
