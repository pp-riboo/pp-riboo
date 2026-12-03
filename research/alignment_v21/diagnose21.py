from utils21 import *
sys.path.insert(0,str(R/'alignment_v19'))
from pipeline19 import sift_refine
def main():
 data=torch.load(ROOT/'cache/pairs.pt',weights_only=True);rows=read(ROOT/'source/pair-records.json');out=[]
 for i,r in enumerate(rows):
  if r['split']!='dev' or r['row']%5:continue
  q=data['query'][i].permute(1,2,0).numpy();ref=data['reference'][i].permute(1,2,0).numpy();old,_=sift_refine(q,ref);sift=cv2.SIFT_create(nfeatures=1500,contrastThreshold=.01);k1,d1=sift.detectAndCompute(cv2.cvtColor(ref,cv2.COLOR_RGB2GRAY),data['rmask'][i].numpy()*255);k2,d2=sift.detectAndCompute(cv2.cvtColor(q,cv2.COLOR_RGB2GRAY),data['qmask'][i].numpy()*255);pairs=[] if d1 is None or d2 is None or len(d2)<2 else [a for a,b in cv2.BFMatcher().knnMatch(d1,d2,k=2) if a.distance<.75*b.distance];out.append({**r,'original':old,'gray_masked_keypoints_reference':len(k1),'gray_masked_keypoints_query':len(k2),'gray_ratio_matches':len(pairs)})
 dump(ROOT/'results/development-sift-diagnosis.json',{'rows':out,'summary':{kind:{'pairs':sum(r['kind']==kind for r in out),'original_success':sum(r['kind']==kind and r['original']['success'] for r in out),'original_matches_median':float(np.median([r['original'].get('matches',0) for r in out if r['kind']==kind])),'gray_ratio_matches_median':float(np.median([r['gray_ratio_matches'] for r in out if r['kind']==kind]))} for kind in ['near','exact']}})
 print(read(ROOT/'results/development-sift-diagnosis.json')['summary'],flush=True)
if __name__=='__main__':main()
