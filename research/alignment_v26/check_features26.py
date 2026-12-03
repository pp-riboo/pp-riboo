from utils26 import *
from pipeline21 import grid_features as old
from features26 import grid_features as new

def main():
 data=torch.load(ROOT/'cache/pairs.pt',weights_only=True,mmap=True);records=read(ROOT/'source/pair-records.json');f=torch.zeros(64,56,56);counts={'old_points':0,'old_outside':0,'new_points':0,'new_outside':0}
 for i,r in enumerate(records):
  if r['split']!='dev':continue
  for name,fn in [('old',old),('new',new)]:
   _,xy=fn(f,data['rmask'][i].numpy());p=np.rint(xy).astype(int);outside=int((data['rmask'][i].numpy()[p[:,1],p[:,0]]==0).sum());counts[name+'_points']+=len(xy);counts[name+'_outside']+=outside
 assert counts['new_outside']==0
 dump(ROOT/'results/grid-validity.json',{'passed':True,'development_only':True,**counts});print(counts,flush=True)
if __name__=='__main__':main()
