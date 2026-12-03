"""Train-only view-label and contrastive-negative visual sanity check."""
from view20 import *
from detector20 import Detector
from PIL import ImageDraw

def main():
 setup();rows=read(ROOT/'development-records.json');g=read(ROOT/'source/templates-development.json')['records'];selected=[]
 for seq in sorted({r['sequence'] for r in rows if r['split']=='train'})[:3]:selected.append(next(r for r in rows if r['split']=='train' and r['sequence']==seq))
 m=Detector().cuda().eval();m.load_state_dict(torch.load(ROOT/'results/detector.pt',weights_only=True,map_location='cpu')['state']);threshold=read(ROOT/'results/detector-selection.json')['threshold'];canvas=Image.new('RGB',(224*4,250*3),'white');draw=ImageDraw.Draw(canvas);checks=[]
 for i,row in enumerate(selected):
  image=rgb(ROOT/row['path']);pose=np.array(row['camera_to_world']);mesh=g[row['sequence']];rot=rotation_errors(pose[:3,:3][None],np.array([t['rotation'] for t in mesh['templates']]))[0];positive=int(rot.argmin());direction=pose[:3,3]-np.array(mesh['center']);direction/=np.linalg.norm(direction);other=[j for j,t in enumerate(mesh['templates']) if t['direction'][1]*direction[1]<0];negative=min(other,key=lambda j:abs(mesh['templates'][j]['direction'][0]-direction[0])+abs(mesh['templates'][j]['direction'][2]-direction[2]));assert mesh['templates'][negative]['direction'][1]*direction[1]<0
  with torch.no_grad():prob=m(tensor(cv2.resize(image,(320,320)))[None].float().cuda()).sigmoid()[0,0].cpu().numpy()
  view,*_=make_input(image,prob,threshold);panels=[cv2.resize(image,(224,224)),view,rgb(ROOT/mesh['templates'][positive]['path'],224),rgb(ROOT/mesh['templates'][negative]['path'],224)]
  for j,a in enumerate(panels):canvas.paste(Image.fromarray(a),(j*224,i*250+25))
  draw.text((2,i*250+5),row['sequence']+' | photo / predicted-mask query / positive / opposite hemisphere',fill='black');checks.append({'sequence':row['sequence'],'nearest_full_rotation_deg':float(rot.min()),'positive_view_angle':float(angular(direction,np.array(mesh['templates'][positive]['direction']))),'opposite_hemisphere_negative_verified':True})
 canvas.save(ROOT/'previews/train-view-labels.png');dump(ROOT/'results/training-sanity.json',{'train_only':True,'cases':checks,'new_test_pixels_or_gt_used':False});print('Train-only label sanity prepared',flush=True)

if __name__=='__main__':main()
