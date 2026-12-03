from geometry21 import *
def main():
 setup();rows=read(OLD/'development-records.json');manifest=read(OLD/'source/templates-development.json')['records'];selected=[rows[0],next(r for r in rows if r['split']=='dev')];panels=[];notes=[]
 for r in selected:
  photo=rgb(OLD/r['path']);folder=(OLD/r['path']).parent.parent;m=normalized_mesh(folder/'mesh/gt_mesh.ply');pose=np.array(r['camera_to_world']);K=np.loadtxt(folder/'intrinsic'/f'{Path(r['path']).stem}.txt');gt=np.array(Image.open(OLD/r['mask']).convert('L'))>0;q,qm,A=crop(photo,gt,.5);pos=(pose[:3,3]-m['center'])/m['diameter'];ref,mask,xyz=render(m,pose[:3,:3],pos,A@K);over=q.copy();over[mask>0]=(over[mask>0]*.5+np.array([0,220,40])*.5).astype('uint8');intersection=((qm>0)&(mask>0)).sum();iou=float(intersection/max(1,((qm>0)|(mask>0)).sum()));panels.append(np.concatenate([q,ref,over],1));notes.append({'split':r['split'],'sequence':r['sequence'],'render_mask_iou':iou})
 Image.fromarray(np.concatenate(panels,0)).save(ROOT/'previews/train-dev-projection.png');dump(ROOT/'results/projection-inspection.json',notes);print(notes)
if __name__=='__main__':main()
