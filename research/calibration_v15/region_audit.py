import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from experiment import *

def main():
    setup();c=Cache();a=torch.load(ROOT/'cache/features.pt',weights_only=True);b=torch.load(ROOT/'cache/aligned-features.pt',weights_only=True);aligned=read(ROOT/'results/aligned-records.json');by={r['path']:r for r in aligned};out={}
    for cat in c.cats:
        ids=c.ids(cat,'test');positive=[i for i in ids if c.rows[i]['label']];gt=c.t['mask'][positive];count=float(gt.sum());out[cat]={'error_pixels':int(count),'initial_union_error_coverage':float((a['regions'][positive]*gt).sum())/max(1,count),'aligned_union_error_coverage':float((b['regions'][positive]*gt).sum())/max(1,count),'normal_original_alignment_success':sum(by[c.rows[i]['path']]['original_success'] for i in ids if not c.rows[i]['label']),'normal_new_alignment_success':sum(by[c.rows[i]['path']]['new_success'] for i in ids if not c.rows[i]['label']),'missing_original_alignment_success':sum(by[c.rows[i]['path']]['original_success'] for i in positive),'missing_new_alignment_success':sum(by[c.rows[i]['path']]['new_success'] for i in positive)}
    dump(ROOT/'results/region-audit.json',{'by_category':out,'ground_truth_use':'Posthoc region retention diagnostic only, never used in segmentation, reference selection or image feature computation.'});print(json.dumps(out),flush=True)
if __name__=='__main__':main()
