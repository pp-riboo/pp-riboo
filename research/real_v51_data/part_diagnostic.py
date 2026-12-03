"""Score frozen CAD requests on single-part real photos; run score after inferring."""
import argparse
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import sys
import json
import hashlib

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parent
MODELS={'v49':'proposals_v49_native','v50':'target_v50_calibrated','v51':'real_v51'}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(name):
    return json.loads((HERE/name).read_text(encoding='utf-8'))

def put(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def infer():
    assert not (HERE/'part-predictions.json').exists()
    lock=read('part-diagnostic-lock.json')
    for path,expected in lock['sources_sha256'].items():
        assert sha(HERE/path)==expected
    assert sha(HERE/'part-references.json')==lock['reference_sha256']
    for name,folder in MODELS.items():
        assert sha(RESEARCH/folder/'frozen.json')==lock['model_freezes'][name]
    sys.path.insert(0,str(RESEARCH/'real_v51'))
    from runtime51 import runtime49, ProposalMatcher51, np, cv2, torch, Image
    runtime49.setup(5101)
    ref=runtime49.ProposalMatcher49()
    model=ProposalMatcher51()
    generate=ref.generator.generate
    generate.__globals__['HERE']=HERE
    by_ref=defaultdict(list)
    for r in read('part-references.json')['files']:
        assert sha(HERE/r['path'])==r['sha256']
        by_ref[r['part']].append(HERE/r['path'])
    for key,paths in by_ref.items():
        assert len(paths)==72
        ref.bank(key,paths)
        model.bank(key,paths)
    inputs=defaultdict(list)
    for query in lock['inputs']:
        inputs[query['id']].append(query)
    gate=read(RESEARCH/'target_v50_calibrated/frozen.json')['policy']['gate']
    result=[]
    for photo,requests in inputs.items():
        path=HERE/requests[0]['image']
        assert {r['sha256'] for r in requests}=={sha(path)}
        rgb=np.array(Image.open(path).convert('RGB'))
        h,w=rgb.shape[:2]
        small=cv2.resize(rgb,(256,256))
        prob=ref.regions.probabilities(torch.from_numpy(small.copy()).permute(2,0,1)[None])[0]
        base=ref.regions.proposals(small,prob,.5)
        proposals=generate(rgb,prob,base)
        ref.generator=SimpleNamespace(generate=lambda *args:proposals)
        boxes=[(np.asarray(p['box'])*np.array([w,h,w,h])/256).tolist() for p in proposals]
        assert len(boxes)<=60
        for query in requests:
            key=query['requested_id']
            old=ref.analyze(rgb,base,prob,key)
            assert old['proposals'] is proposals
            new=model.analyze_proposals(rgb,proposals,prob,key)
            scores={k:[float(v) for v in vv] for k,vv in (
                ('v49',old['scores']),('v50',new['v50_scores']),('v51',new['scores']))}
            i=int(np.argmax(scores['v50'])) if scores['v50'] else None
            choices={'v49':old['index'],'v50':i if i is not None and scores['v50'][i]>=gate else None,'v51':new['index']}
            result.append(dict(id=photo,target=key,boxes=boxes,scores=scores,choices=choices))
        print('predicted',photo,flush=True)
    put('part-predictions.json',dict(protocol_sha256=sha(HERE/'part-diagnostic-lock.json'),rows=result))

def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/max(1e-8,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def score():
    pred=read('part-predictions.json')
    assert pred['protocol_sha256']==sha(HERE/'part-diagnostic-lock.json')
    protocol=read('part-diagnostic-lock.json')
    labels={r['id']:r for r in protocol['labels']}
    by_image=defaultdict(list)
    for row in pred['rows']:
        by_image[row['id']].append(row)
    out={}
    for version in MODELS:
        correct=bad=wrong_pos=miss=pairwins=top1=coverage=0
        examples=[]
        for photo,requests in by_image.items():
            label=labels[photo]
            positive=next(r for r in requests if r['target']==label['verified_part'])
            absent=[r for r in requests if r is not positive]
            coverage+=any(iou(b,label['box'])>=.5 for b in positive['boxes'])
            idx=positive['choices'][version]
            if idx is None:
                miss+=1
            elif iou(positive['boxes'][idx],label['box'])>=.5:
                correct+=1
            else:
                wrong_pos+=1
            bad+=sum(r['choices'][version] is not None for r in absent)
            top=max(positive['scores'][version],default=-1.)
            other=[max(r['scores'][version],default=-1.) for r in absent]
            wins=sum(float(top>x)+.5*float(top==x) for x in other)
            pairwins+=wins
            top1+=1/(1+sum(top==v for v in other)) if all(top>=v for v in other) else 0.
            examples.append(dict(photo=photo,part=positive['target'],true_peak=top,absent_peaks=other))
        out[version]=dict(photos=len(by_image),target_proposal_available=coverage,correct_localized=correct,
            held_on_present=miss,wrong_location_on_present=wrong_pos,absent_requests=len(pred['rows'])-len(labels),
            false_accept_absent=bad,paired_score_wins=pairwins,identity_top1=top1,score_details=examples)
    put('part-results.json',dict(predictions_sha256=sha(HERE/'part-predictions.json'),by_method=out,
        scoring_script_sha256=sha(Path(__file__)),used_for_fit_or_selection=False))
    print(json.dumps({k:{m:n for m,n in row.items() if m!='score_details'} for k,row in out.items()}))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['infer','score'])
    args=parser.parse_args()
    (infer if args.action=='infer' else score)()
