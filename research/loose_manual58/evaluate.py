from pathlib import Path
import sys, json, hashlib

HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parent
sys.path.insert(0,str(RESEARCH/'photo_manual_v58'))
from scene import ProposalGenerator,proposals,supplement,open_local,identify,get_model,cut,box_iou

def main():
    a=json.loads((HERE/'annotation.json').read_text('utf-8')); p=HERE/a['image']; assert hashlib.sha256(p.read_bytes()).hexdigest()==a['sha256']; photo=open_local(p); sam=proposals(photo,ProposalGenerator()); box=a['bbox_xyxy_norm'];out={}
    scope=['assembled_part_model57','parts_real_v57','assembled_photos58','assembled_part_photos57','assembled_eval57','photo_manual_v58','part_shape58','manual_real_v57','real_v51_data','assemblies_v52','category_v54','category_v55_pairs','category_v56_pairs']; checked=[];hit=[]
    for folder in scope:
        for f in (RESEARCH/folder).glob('*.json'):
            s=f.read_text(encoding='utf-8').lower().replace('%20','_').replace(' ','_');checked.append(f.relative_to(RESEARCH).as_posix())
            if any(term in s for term in ['ziongarage','lego_2x4_brick.jpg',a['sha256'],'7f7bb39ff82df1f282df5bc96cfd1ef66d3ff48d']):hit.append(f.relative_to(RESEARCH).as_posix())
    assert not hit,hit
    for version in ('v57','v58'):
        samples=sam if version=='v57' else sam+supplement(photo,sam);out[version]={}
        for policy in ('candidate','strict'):
            model=get_model(version,policy);preds=identify(samples,model,'31146'); match=[r for r in preds if r['design']=='3001' and box_iou(box,r['box'])>=.5];best=max((box_iou(box,r['box']) for r in preds),default=0)
            specific=identify([(box,cut(photo,box)),([0.,0.,1.,1.],photo)],model,'31146');linked=any(any((s['component'],s['step'],s['page'])==('truck',56,39) for s in r['steps']) for r in match)
            out[version][policy]=dict(auto_regions=len(preds),max_region_iou=float(best),matched_region_iou=[box_iou(box,r['box']) for r in match],located_and_correct=bool(match),correct_manual_link_at_region=linked,annotations_for_assisted_only=box,assisted=specific[0],isolated_full=specific[1],all_automatic_predictions=preds)
            print(version,policy,'regions',len(preds),'IoU',round(best,3),'correct and linked',linked,'crop',specific[0]['design'],'isolated',specific[1]['design'],flush=True)
    (HERE/'results.json').write_text(json.dumps(dict(specific_prior_manifests_checked=checked,source_or_hash_hits=hit,versions=out),indent=2,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__':main()
