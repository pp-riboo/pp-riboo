"""Post-freeze descriptive diagnostics. Never updates a checkpoint or threshold."""
from run import *
from core import view_distance
@torch.no_grad()
def main():
    lock=read(OUT/'frozen.json');assert lock['selected_arm']=='multi';ck=torch.load(OUT/'multi.pt',weights_only=True);net=Net().cuda().eval();net.load_state_dict(ck['state']);features=Features();rows=read(AREA/'records.json');dev=[]
    for r in rows:
        if r['split']!='dev' or r['source']!='public_real_MAD' or r['label']!=0:continue
        q=features.image(r['image'])['features'].float().cuda();bank=torch.stack([features.image(p)['features'] for p in r['references']]).float().cuda();d=view_distance(q,bank);old=features.image(r['reference'])['features'].float().cuda()[None];old_d=float(view_distance(q,old)[0]);dev.append(dict(previous_single_view_distance=old_d,retrieved_distance=float(d.min())))
    pos=[r for r in rows if r['split']=='test' and r['source']=='public_real_MAD' and r['label']==1];pred={r['image']:r for r in read(OUT/'multi-predictions.json')};bins={};items=[]
    for r in pos:
        with Image.open(ROOT/r['mask']) as im:m=np.array(im.convert('L'))>0
        fraction=float(m.mean());name='<=0.5%' if fraction<=.005 else '0.5%-2%' if fraction<=.02 else '>2%';d=features.dataset([r],3);x=d['x'].cuda().float();_,mp=net(x);truth=d['mask'][0,0].bool();p=mp[0,0].sigmoid().cpu();flag=pred[r['image']]['score']>=ck['threshold'];iou=float(((p>=.5)&truth).sum()/((p>=.5)|truth).sum().clamp_min(1))
        bins.setdefault(name,[]).append(flag);items.append(dict(image=r['image'],mask_fraction=fraction,detected=bool(flag),crop_mask_iou=iou,mean_error_mask_score=float(p[truth].mean()),mean_elsewhere_score=float(p[~truth].mean())))
    result=dict(development_normal_retrieval=dict(n=len(dev),previous_single_mean=float(np.mean([r['previous_single_view_distance'] for r in dev])),nearest_mean=float(np.mean([r['retrieved_distance'] for r in dev])),improved=sum(r['retrieved_distance']<r['previous_single_view_distance'] for r in dev),scope='Feature view distance, not measured camera pose'),held_missing_size_bins={k:dict(count=len(v),hits=sum(v)) for k,v in bins.items()},held_crop_iou_mean=float(np.mean([r['crop_mask_iou'] for r in items])),rows=items,test_used_only_for_descriptive_diagnostics=True,checkpoint_unchanged=sha(OUT/'multi.pt')==lock['checkpoints']['multi'])
    write(OUT/'diagnostics.json',result);print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2),flush=True)
if __name__=='__main__':main()
