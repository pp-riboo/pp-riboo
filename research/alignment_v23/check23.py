from pipeline23 import *
from region23 import labels_for
def main():
 gt=np.zeros((64,64),bool);gt[16:48,16:48]=1;part=gt.copy();part[32:]=0;background=np.zeros_like(gt);background[:8,:8]=1;over=np.ones_like(gt);masks=np.stack([gt,part,background,over]);y=labels_for(masks,gt).numpy();assert np.allclose(y[0],[1,1,1]);assert np.allclose(y[1],[.5,1,.5]);assert np.allclose(y[2],[0,0,0]);assert np.allclose(y[3],[1,.25,.25]);assert overlap(gt,gt)==[1,1,1] and overlap(gt,background)==[0,0,0]
 dump(ROOT/'results/controlled-check.json',{'passed':True,'cases':['full_target','pure_partial_target','unrelated_background','oversized_region'],'separate_coverage_and_purity':True,'not_real_image_performance':True});print('Coverage/purity control checks passed',flush=True)
if __name__=='__main__':main()
