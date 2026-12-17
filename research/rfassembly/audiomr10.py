"""Separately checked portion of 76897, not a generic OMR-to-manual step-number conversion."""
from omrshape10 import *
from audiget10 import CAR,PDFCAR,filenames
from functools import lru_cache
@lru_cache(1)
def stock():
    items,sub=car_section()
    assert len(items)==250 and [r['id']for r in items if r['route'][0]==52]==[233,234]
    assert [items[j-1]['design'] for j in [233,234]]==['92583.dat','6180.dat']
    wheels=[r['id']for r in items if r['route'][0]==53 and r['design']=='18977.dat']
    assert wheels==[235,239,243,247]
    data=mesh_of(items,signature(items),sub)
    return items,sub,data
GROUPS_CAR={'roof':[233,234],'tyres':[235,239,243,247],'red_trial':[233,234,251],'round_trial':[233,234,251]}
def hypothetical(name):
    # Body is known. Only the goal changes. Neither extra item belongs to the official instructions.
    assert name in ('red_trial','round_trial')
    base=stock()[0][233]
    m=np.float32(base['rot']).reshape(3,3)
    if name=='red_trial':
        code='3004.dat';color=4;pos=[0,-24,30];sites=[[-10,30],[10,30]]
    else:
        code='6141.dat';color=1;pos=[-50,-8,-10];sites=[[-50,-10]]
    roof=local('6180.dat')[0]
    for a,b in sites:
        z=np.linalg.norm(roof[:,[0,2]]-[a,b],axis=1)
        assert np.count_nonzero((z<8)&(roof[:,1]<-2))>=20
    loc=(np.float32(base['center'])+m@np.float32(pos)).tolist()
    test=dict(id=251,design=code,color=color,center=loc,rot=base['rot'],route=[],tree=[])
    assert np.isclose(local(code)[0][:,1].max(),-pos[1])
    return test
@lru_cache(4)
def car_geometry(variant='stock'):
    parts,sub,normal=stock()
    if variant=='stock':return parts,normal
    q=parts+[hypothetical(variant)]
    edited=mesh_of(q,signature(q),sub)
    # Keep the exact same camera coordinate basis for the hypothetical step and the nominal car.
    return q,(edited[0],normal[1],normal[2],edited[3])
def name_car(variant):return 'omr76897-car-'+variant
def build_record():
    parts,sub,nom=stock()
    assert sha09(PDFCAR)=='fa983114ba339e0a0885f9e5e30cef440c03aa34a60926e3b852b8abc4c10462'
    links=[dict(guide=61,pages=[67,68],mpd_step=52,instances=[233,234],focus='windshield 92583, white roof plate 6180, exclude stickers'),
        dict(guide=62,pages=[69,70],mpd_step=53,instances=list(range(235,251)),focus='4 wheel subassemblies. Only tyre 18977 surfaces are audited for this step.')]
    record=dict(set='76897-1',source=EXPECTED,mpd=1310,section='76897 - Car.ldr',library=sha09(LIB),
        model='https://library.ldraw.org/omr/sets/1119',author='Adrien Pennamen',terms='MPD CCAL 2.0, dependency files retain their original terms.',
        instruction='https://www.lego.com/cdn/product-assets/product.bi.core.pdf/6309078.pdf',pdf=sha09(PDFCAR),
        warning='No sticker sheet, loose accessories, driver or automatic step map. This model counts LDraw instances, not official inventory.',
        added_for_sensitivity_only={k:hypothetical(k)for k in ('red_trial','round_trial')},
        parts=parts,steps=links,sha_shape=nom[3],triangles=sum(len(p[4])for p in nom[0]))
    frozen_file(CAR/'car.json',record)
    return sha09(CAR/'car.json')
def shape_arrays(v):
    parts,(rows,mid,diag,h)=car_geometry(v)
    vertices=[];colors=[];ids=[]
    for i,k,name,x,t,c in rows:
        ids.append(np.full(len(t),i,dtype='u1'))
        vertices.append(x[t])
        colors.append(np.tile(c,(len(t),1)))
    return np.concatenate(vertices),np.concatenate(colors),np.concatenate(ids)
def reference_frame(v,yaw,elev,size):
    import generate as g
    xyz,c,ids=shape_arrays(v)
    _,center,scale,_=stock()[2]
    points=(xyz-center)/scale
    a,b=np.radians([yaw,elev])
    m=np.float32([[np.cos(a),0,-np.sin(a)],[-np.sin(a)*np.sin(b),-np.cos(b),-np.cos(a)*np.sin(b)],[-np.sin(a)*np.cos(b),np.sin(b),-np.cos(a)*np.cos(b)]])
    q=points@m.T
    z=1./(2.8-q[:,:,2]);s=q[:,:,:2]*z[:,:,None]
    area=s[ids<=250];scale=size*.83/np.max(np.ptp(area.reshape(-1,2),axis=0))
    u=size/2+scale*(s-.5*(area.min((0,1))+area.max((0,1))))
    n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);n/=np.linalg.norm(n,axis=1,keepdims=True).clip(1e-10)
    n[n[:,2]<0]*=-1
    lamp=n@np.float32([-.42,-.54,.72])
    color=np.uint8((c*(.72+.34*lamp[:,None])+24*np.maximum(lamp[:,None],0)**10+9).clip(0,255))
    image=g.depth.render(size,u,z,color,(210,214,217)).copy()
    hit=g.depth.render(size,u,z,np.repeat(ids[:,None],3,axis=1),0)[:,:,0]
    return image,hit
if __name__=='__main__':
    print('model',build_record())
    for name in ['stock','red_trial','round_trial']:
        rgb,ids=reference_frame(name,-34,33,780)
        path=CAR/(name+'.png')
        if not path.exists():
            with path.open('xb')as f:f.write(cv2.imencode('.png',rgb[:,:,::-1])[1].tobytes())
        assert np.array_equal(cv2.imread(str(path))[:,:,::-1],rgb)
        print(name,len(np.unique(ids)),int((ids==234).sum()),int((ids==251).sum()),flush=True)
