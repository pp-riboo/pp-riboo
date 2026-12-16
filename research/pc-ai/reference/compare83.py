"""Frozen comparisons. No relabelling or threshold search on historical holdouts.
Regression checks measure exact sites separately from box and mask coverage."""
from detector83 import *
from verify83 import freeze83,aggregate83,vpath,use83,chosen47,load81,forward39,colors35,basic35,fuse,measure39
from focus81 import filtered,exposures25,sparse25
from observe28 import canvas28,many28
from regions83 import get83,targets82,plan83,save82,load30
from copy import deepcopy
REGRESSION=BASE/'regression'
def policy83():
    return dict(source=filehash(BASE/'locked.json'),trial=src('compare83','verify83','detector83','focus81','regions83'),automatic=False,
        policy='Compare v81, the selected RF candidate and equal-step control. Pose, recipes and all decision thresholds fixed. Teacher remains v81 unless a verifier clears every development gate. OMR challenger comparison includes final 3rd epoch of each arm even if unselected. These are not deployed. Hold is existing reserved staged photos or reserved OMR families with new cameras.',
        release='A detector may supply box proposals to the USB preview if screened dev has no more off-object boxes and no >1pp loss on local and public recall and no local small-part degradation. Never promote from test. Full approval disabled.')
def sealed83():
    assert rd(REGRESSION/'plan.json')==policy83()
@torch.inference_mode()
def props83(z):
    init82();seed25(834501)
    if z=='dev':lock83(REGRESSION/'plan.json',policy83())
    else:assert z=='hold'and (BASE/'usb.json').is_file()
    sealed83()
    vision=latest28()
    net=deepcopy(vision.net)
    local=real(z)
    entries={'local':[proxy(s)for s in local],'public':public('dev'if z=='dev'else'audit',96 if z=='dev'else 10000)}
    arms=('base','control','paired')
    print('real projection audit',z,len(local),len(entries['public']),flush=True)
    prepared={}
    for k,bucket in entries.items():
        maps=[]
        for i in range(0,len(bucket),3):
            seq=[canvas28(x[0])for x in bucket[i:i+3]]
            obs=many28(vision,np.stack([p[0]for p in seq]))['combined']
            maps.extend((q,meta)for q,(_,meta)in zip(obs,seq,strict=True))
        prepared[k]=maps
    rows={}
    for name in arms:
        update(net,rd(OUT/'choice.json')['choice'])
        if name!='base':apply83(net,name)
        net.eval();row={'mask':masks(net,local)}
        for source,bucket in entries.items():
            count=Counter()
            for i in range(0,len(bucket),2):
                data=bucket[i:i+2]
                proposed=camera25(net,[v[0]for v in data],.35)
                for j,(im,boxes,sat)in enumerate(data):
                    use=filtered(proposed[j],*prepared[source][i+j])
                    count.update(sparse25(boxes,use,sat))
            row[source]=exposures25(count)
        rows[name]=row
        print('screened',z,name,[(k,row[k]['values']['hit'],row[k]['values']['tiny'],row[k]['values']['off'])for k in entries],'mask',row['mask']['hits'],flush=True)
    dest=REGRESSION/('detector-'+z+'.json')
    lock83(dest,dict(config=filehash(REGRESSION/'plan.json'),stats=rows))
    if z=='dev':
        winner=rd(BASE/'detector.json')['arm']
        baseline=rows['base'];cand=rows[winner]
        eligible=all(cand[k]['values']['off']<=baseline[k]['values']['off'] and cand[k]['recall']>=baseline[k]['recall']-.01 for k in entries)
        eligible=eligible and cand['local']['small']>=baseline['local']['small']
        lock83(BASE/'usb.json',dict(proposals=winner if eligible else'base',verifier=rd(BASE/'locked.json')['arm'],
            dev=filehash(dest),independent=filehash(BASE/'locked.json'),automatic=False))
        print('usb selection',rd(BASE/'usb.json')['proposals'],flush=True)
def local83():
    sealed83();init82();seed25(837201)
    e=load81(chosen47())
    assert rd(BASE/'locked.json')['arm']=='base'
    streams={'base':e.extra}
    for a in ('paired','control'):
        candidate=NS(extra=deepcopy(e.extra))
        streams[a]=use83(candidate,a,3).extra
    combos={};prediction={}
    for i in range(len(plan83('test')['entries'])):
        path=REGRESSION/'inferred'/('%03d.npz'%i)
        if not path.exists():
            d=get83('test',i)
            assert 'positive'not in d and 'gold'not in d
            ctx=colors35(d)
            init=forward39(e.model,d,ctx);pack={}
            for label,network in streams.items():
                a=forward39(network,d,ctx)
                k=basic35(fuse(init,a,e.mix))
                for name in ('confidence','number','x','y'):pack[label+'-'+name]=k[name]
            save82(path,pack)
        prediction[str(i)]=filehash(path)
        if i%15==0:print('blind',i,flush=True)
    lock83(BASE/'predicted.json',dict(fit=filehash(BASE/'locked.json'),trial=filehash(REGRESSION/'plan.json'),predictions=prediction))
    for label in streams:
        items=[]
        for i in range(len(prediction)):
            pred=load30(REGRESSION/'inferred'/('%03d.npz'%i),prediction[str(i)])
            q={key.split('-')[1]:v for key,v in pred.items()if key.startswith(label+'-')}
            rows=measure39('test',i,q,targets82('test',i))
            items.extend(rows)
        stats=aggregate83(items,e.gate['ordinary'])
        combos[label]=stats
        print(label,'visible',stats['visible'],'missing',stats['missing'],'fp',stats['false'],'obstructed',stats['obstructed'],flush=True)
    lock83(REGRESSION/'verifier-test.json',dict(answers=filehash(BASE/'predicted.json'),stats=combos,applied='base'))
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='test':local83()
        else:props83(name)
