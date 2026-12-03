"""Quantify historical small-target and threshold failures, no test-driven tuning."""
from common import *
from geometry import crop_box
def main():
    rows=read(R/'generalization_v10/results/lego/tuned_last_block-predictions.json');records={r['path']:r for r in read(R/'pose_v6/results/lego/records.json')};out={}
    for cat in sorted({r['category'] for r in rows}):
        rs=[r for r in rows if r['category']==cat];positives=[r for r in rs if r['label']];cells=[]
        for r in positives:
            rr=records[r['path']]
            with Image.open(R/rr['mask']) as im:
                im=im.convert('L');im=im.crop(crop_box(im.size));cells.append({str(s):int((np.array(im.resize((s,s),Image.Resampling.NEAREST))>127).sum()) for s in [24,48,96]})
        out[cat]={'v10_threshold':rs[0]['threshold'],'normal_median':float(np.median([r['score'] for r in rs if not r['label']])),'missing_median':float(np.median([r['score'] for r in positives])),'missing_max':max(r['score'] for r in positives),'mask_cells_median':{str(s):float(np.median([c[str(s)] for c in cells])) for s in [24,48,96]},'masks_under4_cells_at24':sum(c['24']<4 for c in cells),'zero_masks_at24':sum(c['24']==0 for c in cells),'small_missing_count':sum(r['mask_fraction']<.005 for r in positives),'small_missing_missed':sum(r['mask_fraction']<.005 and not r['raw_error'] for r in positives)}
    (ROOT/'results').mkdir(exist_ok=True);dump(ROOT/'results/v10-diagnosis.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
