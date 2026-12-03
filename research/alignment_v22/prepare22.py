from utils22 import *
from geometry21 import normalized_mesh,template,crop
def main():
 setup();oldrows=read(V20/'development-records.json');meta=read(V21/'source/pair-records.json');pairs=torch.load(V21/'cache/pairs.pt',weights_only=True);ids=[i for i,r in enumerate(meta) if r['kind']=='near'];q=pairs['query'][ids].clone();rm=pairs['rmask'][ids];qm=pairs['qmask'][ids];refs=pairs['reference'][ids].clone();q=torch.where(qm[:,None]>0,q,torch.tensor(238,dtype=torch.uint8));outrows=[{**oldrows[meta[i]['row']],'path':str((V20/oldrows[meta[i]['row']]['path']).relative_to(R)).replace('\\','/'),'mask':str((V20/oldrows[meta[i]['row']]['mask']).relative_to(R)).replace('\\','/'),'origin':'existing_v21'} for i in ids];images=list(q);refimages=list(refs);del pairs,q,refs,qm,rm;selection=read(ROOT/'source/selection.json');manifest=read(V20/'source/templates-development.json')['records'];oldfolders={r['sequence']:(V20/r['path']).parent.parent for r in oldrows};rows=[r for r in selection['files'] if '/image/' in r['name']];last=None
 for i,r in enumerate(rows):
  seq=r['sequence'];path=ROOT/'public/mobilebrick'/r['name'];folder=path.parent.parent
  if seq!=last:m=normalized_mesh(oldfolders[seq]/'mesh/gt_mesh.ply');last=seq
  photo=rgb(path);maskpath=folder/'mask'/f'{path.stem}.png';mask=np.array(Image.open(maskpath).convert('L'))>0;pose=np.loadtxt(folder/'pose'/f'{path.stem}.txt');im,cm,A=crop(photo,mask,.5);im[cm==0]=238;tt=manifest[seq]['templates'];k=int(np.argmax([np.trace(pose[:3,:3].T@np.array(t['rotation'])) for t in tt]));ref,*_=template(m,tt[k]);images.append(tensor(im));refimages.append(tensor(ref));outrows.append({'path':path.relative_to(R).as_posix(),'mask':maskpath.relative_to(R).as_posix(),'sequence':seq,'split':r['split'],'camera_to_world':pose.tolist(),'width':photo.shape[1],'height':photo.shape[0],'mesh':(oldfolders[seq]/'mesh/gt_mesh.ply').relative_to(R).as_posix(),'origin':'new_v22'})
  if i%100==0:print('New real frames prepared',i,'/',len(rows),flush=True)
 for r in outrows:r['mesh']=(oldfolders[r['sequence']]/'mesh/gt_mesh.ply').relative_to(R).as_posix()
 torch.save({'query':torch.stack(images),'reference':torch.stack(refimages)},ROOT/'cache/ranking-pairs.pt');dump(ROOT/'source/development-records.json',outrows);print('Prepared',len(outrows),'region pairs',flush=True)
if __name__=='__main__':main()
