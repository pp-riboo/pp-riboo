"""Post-score diagnosis only. Does not modify inference, weights, gates or primary metrics."""
from utils23 import *
from geometry21 import normalized_mesh

def nearest(a,b):
 aa=torch.tensor(a,device='cuda',dtype=torch.float32);bb=torch.tensor(b,device='cuda',dtype=torch.float32);dist=torch.cdist(aa,bb);values=torch.cat([dist.min(0).values,dist.min(1).values]).cpu().numpy();return {'mean':float(values.mean()),'p95':float(np.quantile(values,.95))}

def main():
 setup();assert(ROOT/'results/metrics.json').exists();pred={r['path']:r for r in read(ROOT/'results/test-predictions.json')};per=read(ROOT/'results/per-image-metrics.json');bad=[r for r in per['v23'] if r['benchmark']=='legacy18' and r['object_bad10']];meshes={};notes=[];cad={}
 for r in bad:
  path=V20/r['path'];meshpath=path.parent.parent/'mesh/gt_mesh.ply'
  if r['sequence'] not in meshes:
   m=normalized_mesh(meshpath);v=m['vertices'][np.linspace(0,len(m['vertices'])-1,min(3000,len(m['vertices']))).astype(int)];meshes[r['sequence']]=(m,v);raw=meshpath.read_bytes();header=raw[:raw.index(b'end_header')].decode();cad[r['sequence']]={'vertex_color_available':any(' '+x in header for x in ['red','green','blue']),'axis_half_turn_surface_distance_in_diameters':{name:nearest(v@cv2.Rodrigues(axis*np.pi)[0].T,v) for name,axis in [('x',np.array([1.,0.,0.])),('y',np.array([0.,1.,0.])),('z',np.array([0.,0.,1.]))]}}
  m,v=meshes[r['sequence']];pose=np.loadtxt(path.parent.parent/'pose'/f'{path.stem}.txt');pos=(pose[:3,3]-m['center'])/m['diameter'];target=(v-pos)@pose[:3,:3];c=pred[r['path']]['v23']['registration'];estimated=v@np.array(c['rotation_world_to_camera']).T+np.array(c['translation']);notes.append({'path':r['path'],'sequence':r['sequence'],'rotation_error_degrees':r['rotation_error'],'primary_object_error_px224':r['object_error_px224'],'corresponding_vertex_camera_distance_in_diameters':float(np.linalg.norm(estimated-target,axis=1).mean()),'nearest_surface_camera_distance_in_diameters':nearest(estimated,target)})
 dump(ROOT/'results/symmetry-diagnosis.json',{'post_score_only':True,'no_training_or_policy_change':True,'primary_metrics_unchanged':True,'sampled_vertices':3000,'not_a_symmetry_certification_or_replacement_metric':True,'cad':cad,'wrong_accepts':notes});print({'cad':cad,'wrong_accepts':notes},flush=True)
if __name__=='__main__':main()
