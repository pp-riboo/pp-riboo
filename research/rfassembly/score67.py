"""Replay quick search using the original gallery and ranking; only RGB enters the model."""
from focus67 import *
from find54 import frame54
from inspect47 import read47
from query37 import predict37,sort37,readchoice37,book37
def batch67(engine,X):
    name,threshold=readchoice37()
    names=book37('build')
    v=predict37('build',np.stack(X),engine.vision)
    ranked,margin=sort37(v.scores[name])
    return [dict(rank=[names[i]for i in row],accept=bool(m>threshold),gap=float(m),score=float(v.scores[name][j,row[0]]),automatic=False)
        for j,(row,m)in enumerate(zip(ranked,margin))]
def run():
    t=time.perf_counter()
    assert rd(FOLDER/'rule.json')==plan()
    pred=rd(FOLDER/'predictions.json')
    e=vision()
    todo=[]
    store={}
    for k,q in pred.items():
        raw=rawpic(k)
        if k.startswith('p'):store[k+'-orig']=rd(P/'v66/rank'/(k+'.json'))
        else:todo.append((k+'-orig',read47(raw)[0]))
        if q['status']=='FOCUS':todo.append((k+'-roi',canvas28(crop67(frame54(raw),q['roi'])[0])[0]))
    save(FOLDER/'order.json',{k:sha(v.tobytes())for k,v in todo})
    todo.sort(key=lambda x:sha(x[1].tobytes()))
    for j in range(0,len(todo),5):
        batch=todo[j:j+5]
        if not all((FOLDER/'rank'/(k+'.json')).is_file()for k,_ in batch):
            for (k,a),r in zip(batch,batch67(e,[x for k,x in batch]),strict=True):
                save(FOLDER/'rank'/(k+'.json'),r)
        for k,_ in batch:store[k]=rd(FOLDER/'rank'/(k+'.json'))
        print('searched',j+len(batch),len(todo),round(time.perf_counter()-t),'s',flush=True)
    save(FOLDER/'rank.json',store)
    for k,q in pred.items():
        a=store[k+'-orig'];b=store.get(k+'-roi',a)
        print(k,q['status'],a['rank'][0],b['rank'][0],b['accept'])
if __name__=='__main__':run()
