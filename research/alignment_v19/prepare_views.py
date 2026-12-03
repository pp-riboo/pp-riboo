from view_model import *
def main():
 setup();assert not(ROOT/'cache/view-development.pt').exists();rows=read(ROOT/'development-records.json');prob=torch.load(ROOT/'cache/development-foreground.pt',weights_only=True).float().numpy();manifest=read(ROOT/'source/templates-development.json')['records'];images=[];colors=[];masks=[];reference_images={};reference_masks={};geometries={};notes=[]
 for seq,item in manifest.items():
  refs=[rgb(ROOT/r['path'],224) for r in item['templates']];reference_images[seq]=torch.stack([tensor(a) for a in refs]);reference_masks[seq]=torch.tensor(np.stack([mask_descriptor(render_mask(a)) for a in refs]));geometries[seq]={'directions':[r['direction'] for r in item['templates']],'rotations':[r['rotation'] for r in item['templates']],'center':item['center']}
 for i,row in enumerate(rows):
  view,color,desc,info=make_view_input(rgb(ROOT/row['path']),prob[i,0]);images.append(tensor(view));colors.append(tensor(color));masks.append(desc);pose=np.array(row['camera_to_world']);center=np.array(geometries[row['sequence']]['center']);direction=pose[:3,3]-center;direction/=np.linalg.norm(direction);notes.append({'path':row['path'],'sequence':row['sequence'],'split':row['split'],'direction':direction.tolist(),'rotation':pose[:3,:3].tolist(),'crop':info})
 torch.save({'images':torch.stack(images),'colors':torch.stack(colors),'masks':torch.tensor(np.stack(masks)),'references':reference_images,'reference_masks':reference_masks},ROOT/'cache/view-development.pt');dump(ROOT/'view-development-records.json',notes);dump(ROOT/'source/view-geometry-development.json',geometries);print('View training prepared',len(rows),'photos',len(manifest)*288,'reference renders',flush=True)
if __name__=='__main__':main()
