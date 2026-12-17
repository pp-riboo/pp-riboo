"""Project a fully assembled canonical mesh to unknown query pose. The changed part is NEVER supplied."""
from occlusion09 import varied_mesh,save_meta
from sources09 import *
from align09 import observe,load9
from pose09 import Views,gpu9,torch,depth_image
from parts09 import clouds,families
def sample_surface(tri,color,ids,key):
    norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(norm,axis=1)
    rng=np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8],16))
    n=23000
    ix=rng.choice(len(tri),size=n,p=area.astype('d')/area.astype('d').sum())
    u=rng.random((n,1))**.5;v=rng.random((n,1))
    points=(tri[ix,0]*(1-u)+tri[ix,1]*u*(1-v)+tri[ix,2]*u*v)
    tint=color[ix]
    return (gpu9(points),gpu9(tint),.36,.008),torch.tensor(ids[ix],device='cuda')
def pix_cloud(n):
    assert n in [2,3,4]
    base=R/'external_v18'
    name=f'dataset/model{n}/model{n}.obj'
    path=base/'public/pixie'/name
    obj=path.read_bytes()
    idx=read09(base/'source/PIXIE-dataset-tree.json')
    blob=next(x['sha'] for x in idx['tree'] if x['path']==name)
    assert hashlib.sha1(f'blob {len(obj)}\0'.encode()+obj).hexdigest()==blob
    rows=obj.decode('ascii').splitlines()
    v=np.float32([[float(x) for x in l.split()[1:4]] for l in rows if l.startswith('v ')])
    faces=np.int32([[int(x.split('/')[0])-1 for x in l.split()[1:]] for l in rows if l.startswith('f ')])
    assert faces.shape[1]==3 and faces.min()>=0 and faces.max()<len(v)
    v=(v-(v.max(0)+v.min(0))*.5)/np.linalg.norm(np.ptp(v,axis=0))*.35
    return sample_surface(v[faces],np.full((len(faces),3),.5),np.ones(len(faces),'i'),name)
class CADView(Views):
    def __init__(self,key):
        if key.startswith('pixie'):
            obj,labels=pix_cloud(int(key[-1]))
            self.designs=['unknown']
        else:
            v,c,i,self.designs,_=clouds(key)
            obj,labels=sample_surface(v,c,i,key)
        self.instance=labels
        super().__init__(key,obj)
    def owner(self,pose):
        uv,z=self.project(pose)
        uv=uv*pose[:,None,5:]+pose[:,None,3:5]
        z=torch.where(uv.abs().amax(2)<1.,z,z.new_tensor(8.))
        depth,idx=depth_image(uv,z,96)
        label=self.instance[None]*(z<=depth.gather(1,idx))
        ids=torch.zeros((len(z),96*96),device='cuda',dtype=torch.long)
        ids.scatter_reduce_(1,idx,label,reduce='amax',include_self=True)
        return ids.view(-1,96,96)
@torch.no_grad()
def analyze(net,head,key,images,filename):
    obj=CADView(key)
    seen=observe(net,head,images)
    layers=[];owners=[];angles=[];fits=[]
    for obs in seen.split(12):
        h,p,v,_=obj.fit(obs)
        ids=obj.owner(p[:,0])
        layers.append(h);owners.append(ids);angles.append(p);fits.append(v)
    with filename.open('xb') as f:
        np.savez(f,obs=seen.cpu().numpy().astype('f2'),layers=torch.cat(layers).cpu().numpy().astype('f2'),
            p=torch.cat(angles).cpu().numpy(),v=torch.cat(fits).cpu().numpy(),ids=torch.cat(owners).cpu().numpy().astype('uint8'),
            designs=json.dumps(obj.designs))
    return float(torch.cat(fits)[:,0].mean())
def mesh_align(split,net,head):
    keys=families(split)
    for i,key in enumerate(keys):
        name=f'parts-{split}-{i:02}'
        path=D9/(name+'-pose.npz')
        if path.exists():continue
        ims,meta=varied_mesh(split,i)
        save_meta(name,meta)
        fit=analyze(net,head,key,ims,path)
        if i%4==0:print(split,i,len(ims),round(fit,3),flush=True)
if __name__=='__main__':
    n,h=load9()
    for s in ['dev','train']:mesh_align(s,n,h)
