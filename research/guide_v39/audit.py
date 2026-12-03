"""Fixed-model breakdown of the already evaluated render holdout. No retuning."""
import torch,json,hashlib
from train import ROOT,AREA,OUT,read,load,evaluate,write
from model import Net,LABELS
lock=read(OUT/'frozen.json');ck=torch.load(OUT/'model.pt',weights_only=True)
for p,k in [('model.pt','model_sha256'),('normal-bank.pt','bank_sha256')]:assert hashlib.sha256((OUT/p).read_bytes()).hexdigest()==lock[k]
assert hashlib.sha256((AREA/'records.json').read_bytes()).hexdigest()==lock['records_sha256']
records=read(AREA/'records.json')['records'];data=load('test',records,ck['keys']);m=Net(len(ck['keys'])).cuda();m.load_state_dict(ck['state']);_,prob,features=evaluate(m,data)
bank=torch.load(OUT/'normal-bank.pt',weights_only=True);summary={}
for prefix,label in [('paper-','origami'),('','lego')]:
    ids=[i for i,k in enumerate(data['context']) if ck['keys'][k].startswith('paper-')==(label=='origami')]
    p=prob[ids];y=data['y'][ids];pred=p.argmax(1);conf=p.max(1).values
    raw=dict(count=len(ids),accuracy=float((pred==y).float().mean()),normal_count=int((y==0).sum()),normal_false_alarm=int(((pred!=0)&(y==0)).sum()))
    counts={}
    for code in range(len(LABELS)):
        n=int((y==code).sum())
        if n:counts[LABELS[code]]=dict(total=n,correct=int(((pred==code)&(y==code)).sum()))
    accepts=[]
    for j,i in enumerate(ids):
        key=ck['keys'][data['context'][i]];similarity=float((torch.nn.functional.normalize(features[i:i+1],dim=1)@bank[key]['features'].T).max());allowed={0,4,5,6} if label=='origami' else {0,1,2,3};accepts.append(float(conf[j])>=lock['confidence_min'] and similarity>=lock['similarity_min'] and int(pred[j]) in allowed)
    accepted=torch.tensor(accepts);raw.update(by_class=counts,hint_count=int(accepted.sum()),uncertain_count=int((~accepted).sum()),hint_correct=int(((pred==y)&accepted).sum()),normal_false_error_hint=int(((pred!=0)&(y==0)&accepted).sum()))
    summary[label]=raw
summary['scope']='Same-model new render views; no independent real-photo error validation; no settings changed'
write('domain-audit.json',summary);print(json.dumps(summary))
