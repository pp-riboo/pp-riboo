"""Native full-CNN versus shared cached stage3 on four development scenes."""
from runtime50 import *


def main():
    setup(5003);runtime=ProposalMatcher50();scenes=read(DATA/'scenes.json');rows=read(DATA/'rows.json');dev=read(HERE/'development-rows.json');templates=read(RESEARCH/'alignment_v20/source/templates-development.json')['records'];banks=torch.load(DATA/'banks.pt',weights_only=True);records=[]
    chosen=[]
    for role in ['selection','calibration']:
        for kind in ['real','synthetic_occluded']:
            candidates=[r for r in dev[role] if r['kind']==kind]
            row=next((r for r in candidates if selected_index(r['scores'],runtime.policy['gate']) is not None),candidates[0])
            chosen.append(row)
    for row in chosen:
        s=next(s for s in scenes if s['id']==row['scene']);key=row['target'];paths=[(RESEARCH/'alignment_v20'/t['path']).resolve() for t in templates[key]['templates'] if t['roll_quarter_turns']==0];runtime.bank(key,paths)
        rgb=np.array(Image.open(DATA/s['image']).convert('RGB'));small=cv2.resize(rgb,(256,256));prob=runtime.regions.probabilities(tensor(small)[None])[0];base=runtime.regions.proposals(small,prob,.5);direct=runtime.analyze(rgb,base,prob,key)
        assert len(direct['proposals'])==len(s['boxes']) and np.allclose([p['box'] for p in direct['proposals']],s['boxes'],atol=1e-6)
        c=torch.load(DATA/s['cache'],weights_only=True);bank={k:v.cuda() for k,v in banks[key].items()}
        with torch.inference_mode():
            zz=[];tt=[]
            for b in c['lower'].split(32):
                z,t=upper(runtime.model,b.cuda().float());zz.append(z);tt.append(t)
            scores=runtime.head(pair_features(torch.cat(zz),torch.cat(tt),bank,c['geom'].cuda())).sigmoid().cpu().numpy()
        difference=float(np.max(np.abs(scores-np.asarray(direct['scores']))));cached_index=selected_index(scores,runtime.policy['gate'])
        records.append(dict(scene=s['id'],role=s['role'],kind=s['kind'],max_score_difference=difference,cached_index=cached_index,runtime_index=direct['index'],same_selected_index=cached_index==direct['index'],same_boxes=True))
    report=dict(rows=records,max_score_difference=max(r['max_score_difference'] for r in records),all_selected_indices_match=all(r['same_selected_index'] for r in records),tolerance=.002,model_freeze_sha256=sha(HERE/'frozen.json'),selection='first accepted per role/kind when available; no GT criterion',test_images_read=False,policy_retuned=False)
    write(HERE/'runtime-consistency.json',report);assert report['max_score_difference']<=.002 and report['all_selected_indices_match']
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
