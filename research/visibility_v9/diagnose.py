"""Descriptive registration and visibility proxies, never occlusion ground truth."""
from common import *
from geometry import rgb,crop_box,descriptor as old_descriptor
from matching import object_mask,descriptor

def main():
    records=read(ROOT/'results/lego/records.json');new={a['path']:a for a in read(ROOT/'results/lego/alignments.json')};old={a['path']:a for a in read(R/'pose_v6/results/lego/alignments.json')};baseline=read(R/'recall_v8/results/lego/comparison.json')['rows']['v8_retrained_development_threshold'];score={r['path']:r for r in baseline};rows=[]
    for r in records:
        if r['category']!='Scorpion':continue
        a,size=rgb(R/r['path']);mask,mode=object_mask(a);points=old_descriptor(a)['points'];indices=np.rint(points).astype(int).clip(0,383);fraction=float(mask[indices[:,1],indices[:,0]].mean()) if len(points) else None
        inside=None
        if r['label']:
            with Image.open(R/r['mask']) as im:
                total=(np.array(im.convert('L'))>127).sum();inside=float((np.array(im.convert('L').crop(crop_box(size)))>127).sum()/max(1,total))
        rows.append({'path':r['path'],'role':r['role'],'label':r['label'],'v8_score':score.get(r['path'],{}).get('score'),'v8_raw_error':score.get(r['path'],{}).get('raw_error'),'old_alignment_success':old[r['path']]['success'],'new_alignment_success':new[r['path']]['success'],'new_reference_count':len(new[r['path']]['references']),'old_keypoint_fraction_in_bright_component_proxy':fraction,'mask_fraction_inside_crop':inside})
    categories=[]
    for cat in sorted({r['category'] for r in records}):
        subset=[r for r in records if r['category']==cat and r['role']=='test'];categories.append({'category':cat,'test_count':len(subset),'old_alignment_accepted':sum(old[r['path']]['success'] for r in subset),'new_alignment_accepted':sum(new[r['path']]['success'] for r in subset),'new_accepted_missing':sum(new[r['path']]['success'] and r['label'] for r in subset),'new_accepted_normal':sum(new[r['path']]['success'] and not r['label'] for r in subset)})
    observations={'visual_examples':['Scorpion missing7.jpg: old reference opposite view, both methods reject registration','Scorpion missing11.jpg: accepted affine still leaves depth/viewpoint differences; several normal refs disagree','Scorpion missing22.jpg: white end cap visible in normal reference and absent in query','Scorpion normal1.jpg: old accepted affine visibly changes perspective, acceptance is not truepose accuracy'],'occlusion_ground_truth_available':False,'bright_component_mask_is_ground_truth':False,'all_error_area_inside_crop_count':sum(r['mask_fraction_inside_crop']==1 for r in rows if r['label']),'missing_count':sum(r['label'] for r in rows),'category_registration':categories,'rows':rows}
    dump(ROOT/'diagnosis.json',observations);print(json.dumps({k:v for k,v in observations.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
