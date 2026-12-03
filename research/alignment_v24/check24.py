from pipeline24 import *
from region23 import labels_for

def main():
 baseline={'template':0,'fallback_template':0,'direction':[0,0,1],'rotation_camera_to_world':np.eye(3).tolist(),'crop_matrix':np.eye(3).tolist(),'approximate_intrinsic_crop':np.eye(3).tolist()}
 def candidate(score,angle):
  return {'accepted':True,'template':0,'proposal':0,'rotation_world_to_camera':cv2.Rodrigues(np.array([0.,angle,0.]))[0].tolist(),'translation':[0,0,2],'crop_matrix':np.eye(3).tolist(),'approximate_intrinsic_crop':np.eye(3).tolist(),'support_score':score,'rank_score':10.,'frame_fraction':1.,'positive_fraction':1.}
 raw={'baseline':baseline,'candidates':[candidate(.9,0),candidate(.89,np.pi)],'ranked_proposal':0};policy={'threshold':.7,'min_frame':.75,'ambiguity_margin':.03};assert decide24(raw,policy)['registration']['reason']=='competing_whole_shape_orientations';raw['candidates'][1]['support_score']=.8;out=decide24(raw,policy);assert out['registration']['accepted'] and not out['can_advance'];raw['candidates'][0]['frame_fraction']=.5;raw['candidates'][1]['positive_fraction']=.5;assert not decide24(raw,policy)['registration']['accepted'];raw['candidates']=[];assert not decide24(raw,policy)['registration']['accepted']
 gt=np.zeros((64,64),bool);gt[16:48,16:48]=1;part=gt.copy();part[32:]=0;unrelated=np.zeros_like(gt);unrelated[:8,:8]=1;labels=labels_for(np.stack([gt,part,unrelated,np.ones_like(gt)]),gt).numpy();assert np.allclose(labels,[[1,1,1],[.5,1,.5],[0,0,0],[1,.25,.25]])
 a=read(ROOT/'results/lineage-audit.json');assert len(a['v23_direct_trained_checkpoints'])==7
 for node in a['warm_start_edges']:
  visited=set()
  while node in a['warm_start_edges']:assert node not in visited;visited.add(node);node=a['warm_start_edges'][node]
 assert a['warm_start_edges']['alignment_v20/results/view.pt'].endswith('resnet18-f37072fd.pth');assert a['warm_start_edges']['alignment_v20/results/detector.pt']=='alignment_v19/results/detector.pt';assert read(ROOT/'results/replay-audit.json')['passed'];assert set(read(ROOT/'results/lineage-supplement.json')['combined_status'])=={'present_hash_match'}
 dump(ROOT/'results/controlled-check.json',{'passed':True,'cases':['competing_half_turn_orientations','clearly_better_pose','out_of_frame_and_negative_depth','no_pose_candidates','full_partial_background_region_labels','acyclic_checkpoint_lineage','imagenet_not_mad_trained','retained_files_match'],'not_real_photo_accuracy':True,'can_advance':False});print('Controlled inference and lineage checks passed',flush=True)
if __name__=='__main__':main()
