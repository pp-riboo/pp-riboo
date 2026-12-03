"""One-time pre-gradient amendment for pairs prepared with the original point renderer."""
from utils21 import *
def main():
 assert not(ROOT/'results/local.pt').exists();assert not(ROOT/'source/render-amendment.json').exists();data=torch.load(ROOT/'cache/pairs.pt',weights_only=True)
 for i in range(len(data['reference'])):
  a=data['reference'][i].permute(1,2,0).numpy();a=cv2.medianBlur(a,3);a[data['rmask'][i].numpy()==0]=238;data['reference'][i]=tensor(a)
 torch.save(data,ROOT/'cache/pairs.pt');dump(ROOT/'source/render-amendment.json',{'before_gradients':True,'reason':'Train/dev projection visual audit showed fused mesh normal speckle. Median3 RGB only; XYZ/mask/positive labels unchanged.','cache_caveat':'This migration is only for the initial cache built before median3. Fresh prepare21 already includes median3; do NOT run migration on a fresh cache.','inference':'Same median3 after224 crop for cached and fresh references.','source_sha256':sha(ROOT/'geometry21.py')});print('Render cache median3 complete',flush=True)
if __name__=='__main__':main()
