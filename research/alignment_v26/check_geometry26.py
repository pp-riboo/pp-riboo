from utils26 import *
from geometry26 import normalized_mesh,render,template
from render_runtime25 import render_without_cycles as prior
from geometry21 import project,ref_camera
import time

def main():
 setup();row=read(V20/'development-records.json')[0];m=normalized_mesh((V20/row['path']).parent.parent/'mesh/gt_mesh.ply');ts=read(V20/'source/templates-development.json')['records'][row['sequence']]['templates'];out=[]
 for i in [0,17,100,200]:
  t=ts[i];rot,pos,K=ref_camera(t);start=time.perf_counter();old=prior(m,rot,pos,K);a=time.perf_counter()-start;start=time.perf_counter();new=render(m,rot,pos,K);b=time.perf_counter()-start
  assert all(np.array_equal(x,y) for x,y in zip(old,new));im,mask,world,Kc=template(m,t);yy,xx=np.where(mask);uv,z=project(world[yy,xx],rot,pos,Kc);e=np.linalg.norm(uv-np.stack([xx,yy],1),axis=1);assert e.max()<1e-4
  out.append({'template':i,'rgb_mask_world_bit_identical':True,'prior_seconds':a,'optimized_seconds':b,'cropped_world_reprojection_max_px':float(e.max())})
 # Subpixel triangle with no integer raster pixel: safe exclusion must be exact.
 small={'vertices':np.array([[.011,.011,1],[.019,.011,1],[.015,.019,1]]),'faces':np.array([[0,1,2]]),'colors':None}
 args=(small,np.eye(3),np.zeros(3),np.diag([100.,100.,1.]),32);assert all(np.array_equal(x,y) for x,y in zip(prior(*args),render(*args)))
 dump(ROOT/'results/geometry-check.json',{'passed':True,'test_data_used':False,'public_train_mesh_faces':len(m['faces']),'cases':out,'subpixel_triangle':True});print('Geometry checks passed',out,flush=True)
if __name__=='__main__':main()
