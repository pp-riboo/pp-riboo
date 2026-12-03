"""Synthetic scene transformations, never new real captures or error labels."""
import numpy as np
from PIL import Image


def _box(m):
    y,x=np.where(m);return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]


def _patch(rgb,mask,longside):
    x1,y1,x2,y2=_box(mask);a=rgb[y1:y2,x1:x2];m=mask[y1:y2,x1:x2]
    scale=longside/max(m.shape);size=(max(1,round(m.shape[1]*scale)),max(1,round(m.shape[0]*scale)))
    return np.array(Image.fromarray(a).resize(size,Image.Resampling.BILINEAR)),np.array(Image.fromarray(m.astype('uint8')).resize(size,Image.Resampling.NEAREST))>0


def scene(rgb,mask,donor,dm,background,rng,mode):
    canvas=np.array(Image.fromarray(background).resize((640,480),Image.Resampling.BILINEAR));h,w=canvas.shape[:2]
    a,m=_patch(rgb,mask,int(rng.integers(80,241)));ph,pw=m.shape;x=int(rng.integers(8,w-pw-7));y=int(rng.integers(8,h-ph-7))
    full=np.zeros((h,w),bool);full[y:y+ph,x:x+pw]=m;visible=full.copy();canvas[y:y+ph,x:x+pw][m]=a[m]
    placements=[];skipped=0
    # Same-role other LEGO is a real-image cutout, not an incorrect assembly label.
    for j in range(2):
        da,ma=_patch(donor,dm,int(rng.integers(70,181)));dh,dw=ma.shape
        if mode=='occluded' and j==0:
            dx=int(np.clip(x+pw-int(dw*.25),0,w-dw));dy=int(np.clip(y+ph//3,0,h-dh))
        else:
            dx=int(rng.integers(0,w-dw+1));dy=int(rng.integers(0,h-dh+1))
        # Keep at least 65% of target foreground visible; otherwise move occluder.
        cover=np.zeros_like(full);cover[dy:dy+dh,dx:dx+dw]=ma
        if (visible&~cover).sum()<.65*full.sum():
            dx=0 if x>w/2 else w-dw;dy=0 if y>h/2 else h-dh;cover[:]=False;cover[dy:dy+dh,dx:dx+dw]=ma
        if (visible&~cover).sum()<.65*full.sum():
            skipped+=1;continue
        canvas[dy:dy+dh,dx:dx+dw][ma]=da[ma];visible&=~cover;placements.append([dx,dy,dx+dw,dy+dh])
    for _ in range(3):
        size=int(rng.integers(20,60));pattern=rng.integers(0,2,(5,5));pattern[[0,-1],:]=0;pattern[:,[0,-1]]=0
        patch=np.array(Image.fromarray((pattern*240).astype('uint8')).resize((size,size),Image.Resampling.NEAREST))
        mx=int(rng.integers(0,w-size+1));my=int(rng.integers(0,h-size+1))
        if full[my:my+size,mx:mx+size].any():continue
        canvas[my:my+size,mx:mx+size]=np.repeat(patch[:,:,None],3,2)
    assert visible.sum()>=.65*full.sum() and np.all(~visible|full)
    return canvas,full,visible,dict(domain='synthetic_composite',mode=mode,full_target_bbox=_box(full),visible_target_bbox=_box(visible),
                            visible_fraction=float(visible.sum()/full.sum()),target_scale_and_position_changed=True,
                            donors=placements,skipped_donors=skipped,assembly_error_labels=False,real_capture=False,target_label='full unoccluded silhouette bbox',visible_mask_used_for_target_quality=False,mirrored=False)
