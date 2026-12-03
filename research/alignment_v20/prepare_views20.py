from view20 import *

def main():
 setup();assert not(ROOT/'cache/views.pt').exists();rows=read(ROOT/'development-records.json');prob=torch.load(ROOT/'cache/development-foreground.pt',weights_only=True).float().numpy();threshold=read(ROOT/'results/detector-selection.json')['threshold'];manifest=read(ROOT/'source/templates-development.json')['records'];images=[];gtimages=[];masks=[];refs={};refmasks={};geometry={};notes=[]
 for seq,item in manifest.items():
  arrays=[rgb(ROOT/t['path'],224) for t in item['templates']];refs[seq]=torch.stack([tensor(a) for a in arrays]);refmasks[seq]=torch.tensor(np.stack([mask_descriptor(render_mask(a)) for a in arrays]));geometry[seq]={'directions':[t['direction'] for t in item['templates']],'rotations':[t['rotation'] for t in item['templates']],'center':item['center']}
 for i,row in enumerate(rows):
  photo=rgb(ROOT/row['path']);v,c,d,info=make_input(photo,prob[i,0],threshold);images.append(tensor(v));masks.append(d)
  if row['split']=='train':
   target=np.array(Image.open(ROOT/row['mask']).convert('L').resize((320,320),Image.Resampling.NEAREST))>0;vg,*_=make_input(photo,target.astype('float32'),.5);gtimages.append(tensor(vg))
  else:gtimages.append(tensor(v))
  pose=np.array(row['camera_to_world']);direction=pose[:3,3]-np.array(geometry[row['sequence']]['center']);direction/=np.linalg.norm(direction);notes.append({'path':row['path'],'sequence':row['sequence'],'split':row['split'],'origin':row['origin'],'direction':direction.tolist(),'rotation':pose[:3,:3].tolist(),'crop':info})
 torch.save({'images':torch.stack(images),'gt_train_images':torch.stack(gtimages),'masks':torch.tensor(np.stack(masks)),'references':refs,'reference_masks':refmasks},ROOT/'cache/views.pt');dump(ROOT/'view-records.json',notes);dump(ROOT/'source/view-geometry-development.json',geometry);print('View input prepared',len(rows),'photographs',len(manifest),'objects',flush=True)

if __name__=='__main__':main()
