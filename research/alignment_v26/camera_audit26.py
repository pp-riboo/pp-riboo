from utils26 import *
from prepare26 import selection

def main():
 rows,ids=selection();f=np.array(read(V21/'source/training-camera.json')['normalized_focal']);out={}
 for split in ['train','dev']:
  values=[]
  for i in ids:
   r=rows[i]
   if r['split']!=split:continue
   p=V20/r['path'];K=np.loadtxt(p.parent.parent/'intrinsic'/f'{p.stem}.txt');w,h=r['width'],r['height'];normalized=np.array([K[0,0]/w,K[1,1]/h]);values.append([float(np.max(np.abs(f-normalized)/normalized)),float(np.linalg.norm(K[:2,2]/[w,h]-.5)*224)])
  a=np.array(values);out[split]={'photos':len(a),'max_relative_focal_error_median':float(np.median(a[:,0])),'max_relative_focal_error_p95':float(np.quantile(a[:,0],.95)),'max_relative_focal_error_max':float(a[:,0].max()),'principal_offset_frame224_median':float(np.median(a[:,1])),'principal_offset_frame224_max':float(a[:,1].max())}
 dump(ROOT/'results/camera-audit.json',{'test_calibration_used':False,'inference_modified':False,'normalized_focal':f.tolist(),'methods':out});print(out,flush=True)
if __name__=='__main__':main()
