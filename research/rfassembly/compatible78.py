"""Train-only rejection of irrelevant healthy-reference albums. Never treat rejection as a missing part or as approval."""
from manual75 import *
C=P/'v78/compatibility'
def rule():
    return dict(source=src('compatible78','reference74','match74','manual75'),input=filehash(M/'features.json'),
        criterion='Choose a global lower acceptance bound on best pair score to allow at most 5% mismatched-album acceptance. Use Bird, Scorpion and Parrot only. Evaluate every cross-album case in training plus the first 32 frames and full bank. No real or rendered validation or test cutoff search.',
        fixed=filehash(P/'v78/exact/choice.json'),automatic=False)
def packets(name):
    p=M/'codes'/(name+'.npz');assert filehash(p)==rd(M/'features.json')['files'][name]
    with np.load(p)as a:pool=dict(a)
    n=len(inputs74()[name]['bank'])
    return {k:v[:n]for k,v in pool.items()},{k:v[n:]for k,v in pool.items()}
def train():
    seed25(781912);initialize37();save(C/'recipe.json',rule())
    scores=[];good=[]
    for name in ROLES['train']:
        _,q=packets(name)
        for other in ROLES['train']:
            ref,_=packets(other)
            for size in [32,len(ref['deep'])]:
                p=construct75({k:v[:size]for k,v in ref.items()},q)
                (good if name==other else scores).extend(p['score'][:,0].tolist())
        print('training comparison',name,flush=True)
    limit=float(np.sort(scores)[::-1][int(.05*len(scores))])+1.e-6
    gate=dict(cut=limit,mismatched=len(scores),accepted=int(np.sum(np.array(scores)>=limit)),same=len(good),
             retained=int(np.sum(np.array(good)>=limit)),source=filehash(C/'recipe.json'))
    save(C/'gate.json',gate);print(gate,flush=True)
def report():
    import itertools
    seed25(781912);initialize37();gate=rd(C/'gate.json')
    output={};cross={}
    for n in ['Unicorn','Pig','Elephant']:
        with np.load(FOLDER/(n+'.npz'))as a:ok=a['score'][:,0]>=gate['cut']
        output[n]=ok.tolist()
        if n!='Unicorn':
            _,query=packets(n)
            ref,_=packets('Elephant'if n=='Pig'else'Pig')
            alt=construct75(ref,query)
            cross[n]=(alt['score'][:,0]>=gate['cut']).tolist()
    save(C/'held.json',dict(gate=filehash(C/'gate.json'),accepted=output,mismatched=cross))
    report={}
    for n in output:
        q=archive74(OUTPUT/(n+'.npz'))
        q['valid']&=np.bool_(output[n])
        r=report70(q,*target74(n),rd(OUTPUT/'choice.json')['winner']['cut'])
        report[n]=dict(accepted=sum(output[n]),total=len(output[n]),other=sum(cross.get(n,[])),**r)
    save(C/'results.json',report);print(report)
if __name__=='__main__':train();report()
