"""Post-evaluation spatial diagnostics only; no fitting or threshold changes."""
from common import *
from patches import PatchEncoder,PatchHead,extract,correspond,crop_box

@torch.inference_mode()
def main():
    setup();out=ROOT/'results/lego';report=read(out/'comparison.json');enc=PatchEncoder().cuda().eval();enc.load_state_dict(torch.load(out/'encoder.pt',weights_only=True)['state']);rows=[]
    for fold in read(out/'folds.json'):
        cat=fold['held_out'];bank=torch.load(out/(cat+'-normal-bank.pt'),weights_only=True)['features'].cuda();bundle=torch.load(out/(cat+'.pt'),weights_only=True);head=PatchHead().cuda().eval();head.load_state_dict(bundle['state'])
        for r in report['rows']:
            if r['category']!=cat or not r['label']:continue
            x=correspond(extract(enc,R/r['path']),bank).float();p=head((x-bundle['mean'].cuda())/bundle['std'].cuda()).sigmoid().cpu();distance=x[:,-1].cpu()
            with Image.open(R/r['mask']) as im:
                im=im.convert('L');target=torch.from_numpy((np.array(im.crop(crop_box(im.size)).resize((128,128),Image.Resampling.NEAREST))>127).astype(np.float32))[None,None];target=F.max_pool2d(target,4).flatten().bool()
            if not target.any():continue
            rows.append({'path':r['path'],'distance_top10_true_fraction':float(target[distance.topk(10).indices].float().mean()),'head_top10_true_fraction':float(target[p.topk(10).indices].float().mean()),'distance_max_outside_exceeds_inside':bool(distance[~target].max()>distance[target].max()),'head_max_outside_exceeds_inside':bool(p[~target].max()>p[target].max())})
    result={'posthoc_diagnostic_only':True,'model_or_threshold_changed':False,'error_images':len(rows),'mean_distance_top10_true_fraction':float(np.mean([r['distance_top10_true_fraction'] for r in rows])),'mean_head_top10_true_fraction':float(np.mean([r['head_top10_true_fraction'] for r in rows])),'distance_peak_outside_count':sum(r['distance_max_outside_exceeds_inside'] for r in rows),'head_peak_outside_count':sum(r['head_max_outside_exceeds_inside'] for r in rows),'rows':rows}
    dump(ROOT/'patch-ranking-diagnosis.json',result);print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
