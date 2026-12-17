"""Bundle only the reconstructed geometry and explicitly simulated examples in an offline reader."""
import base64, hashlib, json, re, struct
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'private/v41'
TEMPLATE = ROOT / 'browser41.html'
RESULT = OUTPUT / 'riboo-31146.html'
IDENTIFIER = '<!DOCTYPE html>\n<!-- Riboo local guide 41 -->'
SCALE = 100000.
def read(folder, name):
    return json.loads((folder / name).read_text(encoding='utf8'))

def encode(blob):
    return base64.b64encode(blob).decode('ascii')

def checked_path(name, folder):
    p = (ROOT / name)
    if p != p.resolve() or not p.is_relative_to(folder) or not p.is_file():
        raise ValueError('Unsupported asset')
    return p

def decode(name, expected_hash):
    buf = checked_path(name, ROOT / 'private/v23').read_bytes()
    assert hashlib.sha256(buf).hexdigest() == expected_hash
    magic, version, length, offset, kind = struct.unpack_from('<4s4I', buf)
    assert (magic,version,length,kind)==(b'glTF',2,len(buf),0x4e4f534a)
    meta=json.loads(buf[20:20+offset])
    assert meta['extras']['approved'] is False and not meta.get('images')
    def array(idx):
        a=meta['accessors'][idx]
        view=meta['bufferViews'][a['bufferView']]
        assert not any(k in view for k in ('byteStride','uri')) and 'sparse' not in a
        n=a['count']; size={'SCALAR':1,'VEC3':3}[a['type']]
        loc=28+offset+view.get('byteOffset',0)+a.get('byteOffset',0)
        kind={5126:'<f4',5125:'<u4'}[a['componentType']]
        return np.frombuffer(buf,kind,n*size,offset=loc).reshape(n,size)
    return meta, array

def pack(values):
    x=np.rint(np.asarray(values)*SCALE)
    assert np.isfinite(x).all() and np.abs(x).max()<32768
    return x.astype('<i2')

def to_webp(pixels):
    ok,payload=cv2.imencode('.webp',pixels,[cv2.IMWRITE_WEBP_QUALITY,92])
    assert ok
    return 'data:image/webp;base64,'+encode(payload.tobytes())

def miniature(x,t,rgb):
    # Thumbnail only. The reader renders the same mesh in 3D by depth testing.
    y,e=np.deg2rad([35.,31.]);c,s=np.cos(y),np.sin(y);a,b=np.cos(e),np.sin(e)
    mat=np.float32([[c,0,-s],[s*b,-a,c*b],[s*a,b,c*a]])
    pts=x.astype('f')@mat.T
    pts-=.5*(pts.max(0)+pts.min(0))
    faces=pts[t]
    normal=np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
    normal/=np.maximum(1e-8,np.linalg.norm(normal,axis=1,keepdims=True))
    normal[normal[:,2]<0]*=-1
    lighting=np.clip(normal@np.float32([-.38,-.77,.46]),0.,1.)
    colors=np.uint8(np.clip((.71+.28*lighting[:,None])*np.array(rgb)[None,::-1]+6.+lighting[:,None]*17.,0,255))
    z=faces[:,:,2].mean(1)
    grid=np.int32(np.rint(95.5+faces[:,:,:2]*(166./np.ptp(pts[:,:2],axis=0).max())))
    canvas=np.zeros((192,192,4),dtype='u1')
    for i in z.argsort():
        cv2.fillConvexPoly(canvas,grid[i],(*map(int,colors[i]),255))
    return to_webp(cv2.resize(canvas,(104,104),interpolation=cv2.INTER_AREA))

def motions(stage,nodes,table):
    data=[]
    for block in table.get(stage,[]):
        m,tensor=decode(block['file'],block['sha256'])
        assert [x['extras']['slot_id']for x in m['nodes']]==list(nodes)
        anim,=m['animations']
        group=[];diff=None;period=None
        for channel in anim['channels']:
            where=channel['target']; assert where['path']=='translation'
            sampler=anim['samplers'][channel['sampler']]
            assert sampler['interpolation']=='LINEAR'
            frames=tensor(sampler['output'])
            timeline=tensor(sampler['input']).ravel().round(3)
            np.testing.assert_allclose(timeline,[0,.42,1.9,2.8],atol=.00001)
            i=where['node']; name=m['nodes'][i]['extras']['slot_id']
            np.testing.assert_allclose(frames[-1],m['nodes'][i]['translation'],atol=1e-7)
            assert np.array_equal(frames[0],frames[1]) and np.array_equal(frames[-1],frames[-2])
            assert pack(frames[-1]).tolist()==nodes[name][1:]
            delta=pack(frames[0]-frames[-1]).tolist()
            if diff is not None: assert diff==delta
            diff=delta;period=timeline;group.append(name)
        assert period is not None and set(group)==set(block['moving']) and set(group)<=set(nodes)
        assert not any(set(group)&set(a[0])for a in data)
        data.append([group,diff])
    return data

def trials():
    selected=read(OUTPUT,'examples/selected.json')['cases']
    pairs={}
    for k,c in selected.items():
        confirm=read(OUTPUT,'validation/'+k+'.json')['out']
        assert not confirm['automatic'] and c['stage']==confirm['goal']['stage']
        assert confirm['inspection']['suggested'] in (c['uid'],None)
        samples=[]
        for pos in ('before','after'):
            assert c[pos]=='private/v41/examples/'+k+'-'+pos+'.png'
            f=checked_path(c[pos],OUTPUT/'examples')
            # Only serialize pixels of generated pairs. Do not copy metadata, paths, or file names.
            pixels=cv2.imdecode(np.frombuffer(f.read_bytes(),'u1'),cv2.IMREAD_COLOR)
            assert pixels.shape[:2]==(384,384)
            ok,png=cv2.imencode('.png',pixels);assert ok
            samples.append('data:image/png;base64,'+encode(png.tobytes()))
        trial=confirm['inspection']
        pairs[k]=dict(stage=c['stage'],uid=c['uid'],kind=c['category'],images=samples,
                       suggestion=trial['suggested'],point=trial['point'],after=confirm['recheck']['result'])
    assert len(pairs)==8 and sum(p['kind']=='offer'for p in pairs.values())==5
    return pairs

def assemble():
    record=read(OUTPUT,'index.json')
    assert record['automatic'] is False
    views=read(ROOT/'private/v40','protocol.json')['policy']['angles']
    paths=read(ROOT/'private/v23','approaches.json')['results']
    lessons={};shapes={};meshes=[];pieces={};thumbs={};icons=[]
    for stage,entry in record['stages'].items():
        assert re.fullmatch(r'(truck|helicopter)-[0-9]{2}',stage)
        m,tensor=decode(entry['assembly'],entry['integrity'])
        assert [n['extras']['slot_id']for n in m['nodes']]==entry['slots']
        table={};ref={}
        for node in m['nodes']:
            assert 'rotation'not in node and 'scale' not in node and 'matrix'not in node
            meta=node['extras'];uid=meta['slot_id'];mi=node['mesh']
            info=record['pieces'][uid]
            if mi not in ref:
                prim,=m['meshes'][mi]['primitives']
                assert prim['mode']==4
                vertices=pack(tensor(prim['attributes']['POSITION']))
                tri=tensor(prim['indices']).reshape(-1,3)
                assert tri.max()<len(vertices)<65536
                tri=tri.astype('<u2')
                key=(vertices.tobytes(),tri.tobytes())
                if key not in shapes:
                    shapes[key]=len(meshes);meshes.append([encode(blob)for blob in key])
                ref[mi]=(shapes[key],vertices,tri)
            shape,x,t=ref[mi]
            table[uid]=[shape,*pack(node['translation']).tolist()]
            rgb=meta['reference_rgb']
            if uid not in pieces:
                assert info['installed_at']==stage and info['element']==meta['element']
                key=(shape,tuple(rgb))
                if key not in thumbs:
                    thumbs[key]=len(icons);icons.append(miniature(x,t,rgb))
                pieces[uid]=dict(design=info['design'],element=info['element'],source=info['source'],
                                 at=stage,rgb=rgb,icon=thumbs[key],angle=info['recommended'])
            assert pieces[uid]['rgb']==rgb
        default=entry['recommended']
        image,=list((OUTPUT/'views').glob('%s-added-%02d-*.png'%(stage,default)))
        raster=cv2.imdecode(np.frombuffer(image.read_bytes(),'u1'),cv2.IMREAD_COLOR)
        assert raster.shape[0]==raster.shape[1]
        lessons[stage]=dict(nodes=table,focus=entry['focus'],pages=entry['pages'],m=motions(stage,table,paths),
                            first=default,second=entry['next_view'],preview=to_webp(raster))
    assert len(pieces)==270 and len(lessons)==96 and sum(len(a['nodes'])for a in lessons.values())==3415
    assert sum(len(a['m'])for a in lessons.values())==146
    for uid,rec in record['pieces'].items():
        moving=next((g for g,d in lessons[rec['installed_at']]['m']if uid in g),None)
        assert bool(moving)==bool(rec['animation'])
    print('verified',len(lessons),'stages',len(pieces),'placements',len(meshes),'meshes',len(icons),'icons')
    return dict(lessons=lessons,parts=pieces,meshes=meshes,icons=icons,examples=trials(),angles=views)

def build():
    data=assemble()
    template=TEMPLATE.read_text('utf8')
    assert template.startswith(IDENTIFIER)and template.count('**OFFLINE_PAYLOAD**')==1
    inline=json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(',',':'))
    assert not any(bad in inline.lower()for bad in ('</script','file://','users/',chr(99)+':/','private/','http://','https://'))
    page=template.replace('**OFFLINE_PAYLOAD**',inline)
    if RESULT.exists():
        assert not RESULT.is_symlink()and RESULT.resolve()==RESULT
        with RESULT.open('r',encoding='utf8')as src:
            assert src.read(len(IDENTIFIER))==IDENTIFIER
    assert RESULT.parent.resolve()==RESULT.parent
    RESULT.write_bytes(page.encode('utf8'))
    print('generated',RESULT.name,RESULT.stat().st_size,hashlib.sha256(RESULT.read_bytes()).hexdigest()[:18])

if __name__=='__main__':
    build()
