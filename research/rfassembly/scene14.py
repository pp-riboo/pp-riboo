"""Local GLB export of real part geometry. No captured pixel, camera, path or device info enters the model."""
import json,struct,re,numpy as np
from microscope14 import MIC14,M14,A14,CREDIT14,body14,geometry14,additions14,origin14,MODULE14,sha09,frozen_file
from types import SimpleNamespace
def bookcase14(page):
    block,step=origin14(page)
    rows=body14(page)
    return SimpleNamespace(key='paper-micro-'+str(page),rows=rows,geometry=geometry14(page),
        current=additions14(page),ids=[f'P{r["page"]}-B{i}'for i,r in enumerate(rows,1)],
        header=dict(set='LegoMicroscope',module=MODULE14[block][0],manual_step=step,page=page))
def attribute14(case):
    base={'parts':'LDraw.org parts library contributors. Mesh conversion, translations and colors. See license in the source parts.',
          'library':'https://library.ldraw.org/','license':['https://creativecommons.org/licenses/by/2.0/','https://creativecommons.org/licenses/by/4.0/']}
    if case.header['set']=='LegoMicroscope':return dict(base,**CREDIT14)
    if case.header['set']=='10696':
        return dict(base,model='Local educational reference. Independently placed using LEGO 10696 Bestie Bot instructions. Not an official model. Keep local.')
    return dict(base,model='Local inspection only. Rights for each original model remain with its respective authors. Do not redistribute.')
def asset14(case,slot=None,*,insert=False):
    if slot is not None and not (1<=slot<=len(case.rows)):raise ValueError('slot')
    if insert and not (case.header.get('set')=='LegoMicroscope'and case.header['page']==66 and slot==75 and
                       case.rows[slot-1]['design']=='4742.dat'):raise ValueError('no validated direction')
    blocks,center,diag,_=case.geometry
    assert len(blocks)==len(case.rows)>0
    buf=bytearray()
    meta=dict(asset=dict(version='2.0',generator='Local step geometry exporter 14',copyright='LDraw.org library contributors and credited model creators. See extras.',
        extras=attribute14(case)),scene=0,scenes=[dict(nodes=list(range(len(blocks))))],accessors=[],bufferViews=[],nodes=[],meshes=[],materials=[])
    def data(t,role):
        arr=np.ascontiguousarray(t,dtype='<f4' if role!='index'else '<u4')
        assert np.isfinite(arr).all()
        dim=arr.shape[1]if arr.ndim==2 else 1
        size=arr.shape[0]
        assert size>0 and dim in (1,3)
        view=dict(buffer=0,byteOffset=len(buf),byteLength=arr.nbytes)
        if role in ('position','index'):view['target']=34962 if role=='position'else 34963
        off=len(meta['bufferViews']);meta['bufferViews'].append(view)
        item=dict(bufferView=off,componentType=5125 if role=='index'else 5126,count=int(size),type='VEC3'if dim==3 else 'SCALAR')
        if role!='index':
            item.update(min=arr.reshape(-1,dim).min(0).tolist(),max=arr.reshape(-1,dim).max(0).tolist())
        meta['accessors'].append(item)
        buf.extend(arr.tobytes())
        return len(meta['accessors'])-1
    mat={};copies={}
    for i,key,design,xyz,faces,color in blocks:
        r=case.rows[i-1]
        assert re.fullmatch('[0-9a-zA-Z_-]+[.]dat',design)and 0<i<=len(blocks)
        # Convert the vision renderer's mirrored X back to right-handed glTF, metres, Y up.
        x=(xyz-center)*np.float32([-1,1,1])
        offset=.5*(x.max(0)+x.min(0))
        local=np.round(x-offset,7).astype('f')
        tri=faces[:,[0,2,1]].astype('i')
        vec=local[tri]
        keep=np.linalg.norm(np.cross(vec[:,1]-vec[:,0],vec[:,2]-vec[:,0]),axis=1)>1.e-12
        tri=tri[keep]
        assert len(tri)
        rgb=np.float32(color)/255.
        tint='reference'
        if slot:
            if i==slot:rgb=np.float32([.98,.38,.075]);tint='position marker'
            else:rgb=rgb*.56+rgb.mean()*.19+.11
        name=tuple(rgb.round(4))
        if name not in mat:
            c=np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
            mat[name]=len(meta['materials'])
            meta['materials'].append(dict(name=tint,doubleSided=True,
                pbrMetallicRoughness=dict(baseColorFactor=c.clip(0,1).tolist()+[1.],metallicFactor=0.,roughnessFactor=.48)))
        # Reuse repeated geometry, but retain each physical installation as a separate node.
        geom=(design,mat[name],local.tobytes(),tri.tobytes())
        if geom not in copies:
            a=data(local,'position');b=data(tri.reshape(-1),'index')
            copies[geom]=len(meta['meshes'])
            meta['meshes'].append(dict(name=design,primitives=[dict(attributes=dict(POSITION=a),indices=b,mode=4,material=mat[name])]))
        labels=dict(slot=int(i),design=design,mark=bool(i==slot),added=bool(i in case.current),
                    reference_rgb=np.array(color).clip(0,255).astype('u1').tolist())
        for label in ['page','module','step','joined_on','omr_step','ldr_step']:
            if label in r:labels[label]=r[label]
        node=dict(name=f'B{i:03d} · {design}',mesh=copies[geom],translation=offset.tolist(),extras=labels)
        meta['nodes'].append(node)
        if insert and i==slot:
            seq=np.float32([0,.55,1.65,2.7,3.7,4.35])
            path=np.float32([.025,.025,0.,0.,.025,.025])[:,None]*np.float32([0,1,0])+offset
            u=data(seq,'clock');v=data(path,'movement')
            meta['animations']=[dict(name='4742 • illustrative insertion from above, orange marks target',
                samplers=[dict(input=u,output=v,interpolation='LINEAR')],
                channels=[dict(sampler=0,target=dict(node=i-1,path='translation'))])]
    meta['buffers']=[dict(byteLength=len(buf))]
    meta['extras']=dict(approved=False,photo_overlay=False,source=case.header['set'],geometry_units='metres',
         display='Orange indicates the requested slot, not the official part color.'if slot else 'Reference colors')
    text=json.dumps(meta,separators=(',',':'),allow_nan=False,ensure_ascii=True).encode('utf8')
    text+=b' '*((-len(text))%4)
    return struct.pack('<4sIIII',b'glTF',2,len(text)+len(buf)+28,len(text),0x4e4f534a)+text+struct.pack('<II',len(buf),0x004e4942)+bytes(buf)
def validate14(content,case,slot=None):
    magic,v,size,tlen,typ=struct.unpack_from('<4sIIII',content)
    assert magic==b'glTF'and v==2 and size==len(content)and typ==0x4e4f534a and tlen%4==0
    m=json.loads(content[20:20+tlen].decode('utf8'));p=20+tlen
    amount,t=struct.unpack_from('<II',content,p)
    binary=content[p+8:]
    assert amount==len(binary)==m['buffers'][0]['byteLength'] and amount%4==0 and t==0x004e4942
    def get(ix):
        z=m['accessors'][ix];w=m['bufferViews'][z['bufferView']]
        dt={5125:'<u4',5126:'<f4'}[z['componentType']]
        amt=z['count'];dim={'SCALAR':1,'VEC3':3}[z['type']]
        assert w['byteOffset']%4==0 and w['byteLength']==amt*dim*4
        ar=np.frombuffer(binary,dtype=dt,offset=w['byteOffset'],count=amt*dim).reshape(amt,dim)
        if 'min'in z:
            assert z['min']==ar.min(0).tolist()and z['max']==ar.max(0).tolist()
        return ar
    items,cen,_,_=case.geometry
    assert m['scenes'][0]['nodes']==list(range(len(items)))and len(items)==len(m['nodes'])
    triangles=0
    for i,item in enumerate(m['nodes']):
        z=m['meshes'][item['mesh']]['primitives'][0]
        x=get(z['attributes']['POSITION'])
        tri=get(z['indices']).ravel()
        assert len(tri)%3==0 and int(tri.max())<len(x)
        assert item['extras']['slot']==i+1 and item['extras']['design']==case.rows[i]['design']
        assert item['extras']['mark']==(i+1==slot)
        np.testing.assert_allclose(x+np.array(item['translation']),(items[i][3]-cen)*np.array([-1,1,1]),atol=2.e-7,rtol=1.e-6)
        triangles+=len(tri)//3
    if 'animations'in m:
        a=m['animations'][0];u=a['samplers'][0]
        assert a['channels'][0]['target']==dict(node=slot-1,path='translation')
        start=get(u['input']).ravel();path=get(u['output'])
        assert len(start)==len(path)and np.all(np.diff(start)>0)
        np.testing.assert_allclose(path[2],m['nodes'][slot-1]['translation'])
        assert path[0,1]>path[2,1]
    return dict(slots=len(items),meshes=len(m['meshes']),triangles=triangles,animation='animations'in m,byte_length=len(content))
def export14(c,name,slot=None,insert=False):
    if not re.fullmatch('[a-z][0-9a-z-]{0,48}',name):raise ValueError('name')
    base=M14/'guides';base.mkdir(exist_ok=True)
    p=base/(name+'.glb')
    if base.is_symlink()or base.resolve().parent!=M14.resolve()or p.is_symlink():raise ValueError('unsafe guide destination')
    content=asset14(c,slot,insert=insert)
    result=validate14(content,c,slot)
    if p.exists():
        if content!=p.read_bytes():raise ValueError('already exists')
    else:
        with p.open('xb')as f:f.write(content)
    return dict(**result,slot=slot,sha=sha09(p),path=p.relative_to(A14).as_posix())
if __name__=='__main__':
    result={}
    for page in [31,61,65,66,69]:
        c=bookcase14(page)
        info=export14(c,'microscope-p'+str(page),75 if page==66 else None,page==66)
        result[str(page)]=info
        print(page,info['slots'],info['triangles'],info['animation'],info['byte_length'],flush=True)
    frozen_file(MIC14/'scene-check.json',dict(pages=result,exporter=sha09(A14/'scene14.py'),reference=sha09(MIC14/'pages.json')))
