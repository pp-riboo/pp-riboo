import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from roi import *
from geometry import rgb
from PIL import ImageDraw

def main():
    setup();c=Cache();old=R/'reference_v14';prev=R/'calibration_v15';p14={r['path']:r for r in read(old/'results/aligned/roi_support-ensemble-matched-predictions.json')};p15={r['path']:r for r in read(prev/'results/expanded/ensemble-predictions.json')};a14={r['path']:r for r in read(old/'results/aligned-records.json')};a15={r['path']:r for r in read(prev/'results/aligned-records.json')};f14=torch.load(old/'cache/aligned-features.pt',weights_only=True);f15=torch.load(prev/'cache/aligned-features.pt',weights_only=True);report={}
    for cat in c.cats:
        ids=c.ids(cat,'test');pos=[i for i in ids if c.rows[i]['label']];normal=[p15[c.rows[i]['path']]['score'] for i in ids if not c.rows[i]['label']];lost=[i for i in pos if p14[c.rows[i]['path']]['raw_error'] and not p15[c.rows[i]['path']]['raw_error']];rows=[]
        for i in lost:
            p=c.rows[i]['path'];gt=c.t['mask'][i];n=float(gt.sum());rows.append({'path':p,'v14_score':p14[p]['score'],'v14_threshold':p14[p]['threshold'],'v15_score':p15[p]['score'],'v15_threshold':p15[p]['threshold'],'v15_above_all_test_normals':p15[p]['score']>max(normal),'reference_changed':a14[p]['reference']!=a15[p]['reference'],'v14_registered':a14[p]['new_success'],'v15_registered':a15[p]['new_success'],'v14_error_region_coverage':float((gt*f14['regions'][i]).sum())/max(1,n),'v15_error_region_coverage':float((gt*f15['regions'][i]).sum())/max(1,n)})
        report[cat]={'lost_hits':len(lost),'gained_hits':sum(not p14[c.rows[i]['path']]['raw_error'] and p15[c.rows[i]['path']]['raw_error'] for i in pos),'lost_above_all_test_normals':sum(r['v15_above_all_test_normals'] for r in rows),'lost_reference_changes':sum(r['reference_changed'] for r in rows),'lost_registration_failures':sum(not r['v15_registered'] for r in rows),'rows':rows}
        if cat not in ['Bird','Scorpion','Unicorn']:continue
        sheet=Image.new('RGB',(720,210*max(1,min(4,len(lost)))),'white');draw=ImageDraw.Draw(sheet)
        for y,i in enumerate(lost[:4]):
            p=c.rows[i]['path'];gt=c.t['mask'][i,0].numpy();im=Image.fromarray(rgb(R/p)[0]);overlay=np.array(im.resize((96,96))).copy();overlay[gt>.5]=[255,0,0]
            panels=[(im,Path(p).stem+' query'),(Image.fromarray(rgb(R/a14[p]['reference'])[0]),'v14 normal'),(Image.fromarray(rgb(R/a15[p]['reference'])[0]),'v15 normal'),(Image.fromarray(overlay),'GT diagnostic only')]
            for x,(panel,label) in enumerate(panels):sheet.paste(panel.resize((180,180)),(180*x,210*y));draw.text((180*x,210*y+182),label,fill='black')
        sheet.save(ROOT/'previews'/f'{cat}-lost.png')
    dump(ROOT/'results/v15-diagnosis.json',{'by_category':report,'scope':'Posthoc reused-test diagnostic only; test normal maximum and GT masks never select parameters'});print(json.dumps({k:{a:b for a,b in v.items() if a!='rows'} for k,v in report.items()}),flush=True)
if __name__=='__main__':main()
