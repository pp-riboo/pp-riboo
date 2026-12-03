import json,torch
from train import *
old=torch.load(ROOT/'research/guide_v39/results/model.pt',weights_only=True)
new=torch.load(OUT/'model.pt',weights_only=True)
records=[r for r in read(AREA/'records.json')['records'] if r['model_key'] in old['keys']]
result={'scope':'New render views of shared stages only; frozen models; not real-photo accuracy'}
d=load('test',records,old['keys']);original=d['context'].clone()
for version,ck in [('v39',old),('v40',new)]:
 d['context']=torch.tensor([ck['keys'].index(old['keys'][i]) for i in original]);m=Net(len(ck['keys'])).cuda();m.load_state_dict(ck['state']);result[version]=evaluate(m,d)[0]
write('comparison.json',result);print(json.dumps(result))
