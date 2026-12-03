"""Geometry-only perspective point rasterizer. Never reads query images or poses."""
from utils20 import *

def read_mesh(path):
 data=Path(path).read_bytes();end=data.index(b'end_header\n')+len(b'end_header\n');header=data[:end].decode();assert 'binary_little_endian' in header;nv=int(header.split('element vertex ')[1].splitlines()[0]);nf=int(header.split('element face ')[1].splitlines()[0]);properties=header.split('element vertex ')[1].split('element face ')[0].splitlines()[1:];types={'double':'<f8','float':'<f4','uchar':'u1','uint':'<u4','int':'<i4'};dtype=[]
 for line in properties:
  if line.startswith('property '):_,t,name=line.split();dtype.append((name,types[t]))
 dt=np.dtype(dtype);a=np.frombuffer(data,dtype=dt,count=nv,offset=end);v=np.stack([a[k] for k in ['x','y','z']],1).astype(np.float32);faces=np.frombuffer(data,dtype=np.dtype([('count','u1'),('ids','<u4',(3,))]),count=nf,offset=end+dt.itemsize*nv);assert (faces['count']==3).all();f=faces['ids'];n=np.zeros_like(v)
 for start in range(0,len(f),200000):
  ff=f[start:start+200000];tri=v[ff];nn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);nn/=np.linalg.norm(nn,axis=1,keepdims=True).clip(1e-12)
  for k in range(3):np.add.at(n,ff[:,k],nn)
 n/=np.linalg.norm(n,axis=1,keepdims=True).clip(1e-12);center=.5*(v.min(0)+v.max(0));diameter=np.linalg.norm(v.max(0)-v.min(0));ids=np.linspace(0,len(v)-1,min(len(v),160000)).round().astype(int)
 return {'vertices':v[ids],'normals':n[ids],'center':center,'diameter':float(diameter),'vertex_count':nv,'face_count':nf}

def raster(vertices,normals,rotation,position,intrinsic,size=256):
 q=(vertices-position)@rotation;visible=q[:,2]>1e-5;q=q[visible];n=normals[visible];uv=q[:,:2]/q[:,2:];u=np.rint(uv[:,0]*intrinsic[0,0]+intrinsic[0,2]).astype(int);v=np.rint(uv[:,1]*intrinsic[1,1]+intrinsic[1,2]).astype(int);inside=(u>=0)&(u<size)&(v>=0)&(v<size);q=q[inside];n=n[inside];u=u[inside];v=v[inside];canvas=np.full((size,size),238,np.uint8);mask=np.zeros((size,size),np.uint8)
 if len(q):
  order=np.argsort(-q[:,2]);shade=(180*(.35+.65*np.abs(n@(-rotation[:,2])))).astype(np.uint8);canvas[v[order],u[order]]=shade[order];mask[v,u]=255
  filled=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));holes=(filled>0)&(mask==0)
  if holes.any():canvas=cv2.inpaint(canvas,holes.astype('uint8')*255,3,cv2.INPAINT_TELEA)
  mask=filled
 return np.repeat(canvas[:,:,None],3,2),mask

def camera(direction):
 forward=-np.asarray(direction);up=np.array([0.,1.,0.]);right=np.cross(forward,up)
 if np.linalg.norm(right)<1e-6:up=np.array([0.,0.,1.]);right=np.cross(forward,up)
 right/=np.linalg.norm(right);down=np.cross(forward,right);return np.stack([right,down,forward],1)

def templates(mesh,folder):
 folder.mkdir(parents=True,exist_ok=True);manifest=[];v=(mesh['vertices']-mesh['center'])/mesh['diameter'];n=mesh['normals'];K=np.array([[260.,0.,128.],[0.,260.,128.],[0.,0.,1.]])
 for vi,(elevation,azimuth) in enumerate((e,a) for e in [-75,-45,-15,15,45,75] for a in range(0,360,30)):
  e,a=np.radians([elevation,azimuth]);direction=np.array([np.cos(e)*np.cos(a),np.sin(e),np.cos(e)*np.sin(a)]);rotation=camera(direction);image,mask=raster(v,n,rotation,direction*1.5,K);crop,info=object_crop(image,mask/255,256);assert info['found']
  for roll in range(4):
   angle=roll*np.pi/2;mat=np.array([[np.cos(angle),np.sin(angle),0.],[-np.sin(angle),np.cos(angle),0.],[0.,0.,1.]]);rr=rotation@mat.T;name=f'{vi:03d}-{roll}.png';p=folder/name;Image.fromarray(np.ascontiguousarray(np.rot90(crop,roll))).save(p);manifest.append({'path':p.relative_to(ROOT).as_posix(),'view_index':vi,'roll_quarter_turns':roll,'direction':direction.tolist(),'rotation':rr.tolist(),'sha256':sha(p)})
 return manifest

def main():
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['development','external'],default='development');parser.add_argument('--wait',action='store_true');args=parser.parse_args();setup();selection=read(ROOT/'source/selection.json');records={}
 import time
 for seq,split in sorted(selection['sequences'].items()):
  if (split=='external')!=(args.split=='external'):continue
  p=ROOT/'public/mobilebrick'/seq/'mesh/gt_mesh.ply';expected=next(r['size'] for r in selection['files'] if r['name']==seq+'/mesh/gt_mesh.ply')
  if args.wait:
   while not p.exists() or p.stat().st_size!=expected:time.sleep(10)
  mesh=read_mesh(p);records[seq]={'split':split,'mesh_sha256':sha(p),'center':mesh['center'].tolist(),'diameter':mesh['diameter'],'vertex_count':mesh['vertex_count'],'face_count':mesh['face_count'],'templates':templates(mesh,ROOT/'renders'/seq)};print('Rendered',seq,288,flush=True)
 dump(ROOT/f'source/templates-{args.split}.json',{'source_sha256':sha(Path(__file__)),'protocol_sha256':sha(ROOT/'protocol.json'),'records':records,'query_gt_used':False})
if __name__=='__main__':main()
