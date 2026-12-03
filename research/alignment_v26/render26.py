"""Same frozen renderer arithmetic; break the recursive local function cycle."""
from utils26 import *
from geometry25 import cpu_render

@torch.inference_mode()
def render_without_cycles(m,rot,pos,K,size=224):
 # Exact triangle pixel coverage and perspective-correct surface interpolation.
 if '_gpu' not in m:m['_gpu']=(torch.tensor(m['vertices'],device='cuda',dtype=torch.float64),torch.tensor(m['faces'],device='cuda'))
 v,f=m['_gpu'];r=torch.tensor(rot,device='cuda',dtype=v.dtype);p=torch.tensor(pos,device='cuda',dtype=v.dtype);k=torch.tensor(K,device='cuda',dtype=v.dtype);cam=(v-p)@r;z=cam[:,2];fz=z[f]
 if ((fz.min(1).values<1e-4)&(fz.max(1).values>=1e-4)).any():
  a=cpu_render(m['vertices'],m['faces'],rot,pos,K,size=(size,size),colors=m['colors']);return a.rgb,a.mask.astype('uint8'),a.world.astype('float32')
 uvw=cam@k.T;uv=uvw[:,:2]/uvw[:,2:].clamp_min(1e-8);tri=uv[f];a,b,c=tri.unbind(1);area=(b[:,1]-c[:,1])*(a[:,0]-c[:,0])+(c[:,0]-b[:,0])*(a[:,1]-c[:,1]);lo=tri.min(1).values.ceil().clamp(0,size-1).long();hi=tri.max(1).values.floor().clamp(0,size-1).long();valid=(fz.min(1).values>=1e-4)&(area.abs()>1e-12)&(tri.max(1).values.min(1).values>=0)&(tri.min(1).values.max(1).values<size);valid=valid&(hi>=lo).all(1);indices=torch.where(valid)[0];depth=torch.full((size*size,),float('inf'),device='cuda',dtype=v.dtype);winner=torch.full((size*size,),len(f),device='cuda',dtype=torch.long)
 def process(ids):
  widths=hi[ids]-lo[ids]+1;counts=widths.prod(1);total=int(counts.sum())
  if total>2000000 and len(ids)>1:process(ids[:len(ids)//2]);process(ids[len(ids)//2:]);return
  if not total:return
  owner=torch.repeat_interleave(torch.arange(len(ids),device='cuda'),counts);offset=torch.arange(total,device='cuda')-torch.repeat_interleave(counts.cumsum(0)-counts,counts);fi=ids[owner];xx=lo[fi,0]+offset%widths[owner,0];yy=lo[fi,1]+offset//widths[owner,0];u=((b[fi,1]-c[fi,1])*(xx-c[fi,0])+(c[fi,0]-b[fi,0])*(yy-c[fi,1]))/area[fi];w=((c[fi,1]-a[fi,1])*(xx-c[fi,0])+(a[fi,0]-c[fi,0])*(yy-c[fi,1]))/area[fi];bary=torch.stack([u,w,1-u-w],1);inside=(bary>=-1e-9).all(1);fi=fi[inside];pixel=(yy*size+xx)[inside];dd=1/(bary[inside]/fz[fi]).sum(1);depth.scatter_reduce_(0,pixel,dd,reduce='amin');take=dd==depth[pixel];winner.scatter_reduce_(0,pixel[take],fi[take],reduce='amin')
 # First pass establishes depth; second pass resolves winners against final depth.
 for ids in indices.split(8192):process(ids)
 winner.fill_(len(f))
 for ids in indices.split(8192):process(ids)
 del process
 mask=winner<len(f);pixels=torch.where(mask)[0];fi=winner[mask];xx=pixels%size;yy=pixels//size;u=((b[fi,1]-c[fi,1])*(xx-c[fi,0])+(c[fi,0]-b[fi,0])*(yy-c[fi,1]))/area[fi];w=((c[fi,1]-a[fi,1])*(xx-c[fi,0])+(a[fi,0]-c[fi,0])*(yy-c[fi,1]))/area[fi];weights=torch.stack([u,w,1-u-w],1)/fz[fi]*depth[pixels,None];xyz=torch.zeros((size*size,3),device='cuda',dtype=v.dtype);xyz[pixels]=(weights[:,:,None]*v[f[fi]]).sum(1);image=torch.full((size*size,3),238.,device='cuda',dtype=v.dtype)
 if m['colors'] is not None:color=torch.tensor(m['colors'],device='cuda',dtype=v.dtype);image[pixels]=(weights[:,:,None]*color[f[fi]]).sum(1)
 else:
  points=v[f[fi]];normal=torch.linalg.cross(points[:,1]-points[:,0],points[:,2]-points[:,0]);normal=F.normalize(normal,dim=1);image[pixels]=(180*(.35+.65*(normal@r[:,2]).abs()))[:,None]
 return image.clamp(0,255).round().byte().reshape(size,size,3).cpu().numpy(),mask.reshape(size,size).byte().cpu().numpy(),xyz.reshape(size,size,3).float().cpu().numpy()
