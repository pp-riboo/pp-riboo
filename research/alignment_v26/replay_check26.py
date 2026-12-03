"""Check retained old-render development capability; never use evaluation labels."""
from utils26 import *
from train26 import evaluate,LocalDescriptor

def main():
 setup();data=torch.load(V21/'cache/pairs.pt',weights_only=True,mmap=True);records=read(V21/'source/pair-records.json');ids=[i for i,r in enumerate(records) if r['split']=='dev'];result={}
 for name,path in [('old',V21/'results/local.pt'),('v26',ROOT/'results/local.pt')]:
  m=LocalDescriptor().cuda().eval();m.load_state_dict(torch.load(path,weights_only=True)['state']);metric,details=evaluate(m,data,records,ids);result[name]={'metrics':metric,'details':details}
 dump(ROOT/'results/replay-development.json',result);print({k:v['metrics'] for k,v in result.items()},flush=True)
if __name__=='__main__':main()
