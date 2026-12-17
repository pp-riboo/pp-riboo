"""Animated glTFs generated only for mechanically supported connector directions in a given stage."""
from route23 import *
MOTION23=S23/'motion'
MOVES23=S23/'approaches.json'
KEY23=[0.,.42,1.9,2.8]
def split23(content):
    n=struct.unpack_from('<I',content,12)[0]
    meta=json.loads(content[20:20+n])
    s,k=struct.unpack_from('<II',content,20+n)
    assert k==0x004e4942 and s==len(content)-n-28
    return meta,bytearray(content[n+28:])
def combined23(meta,buf):
    assert len(buf)%4==0
    meta['buffers'][0]['byteLength']=len(buf)
    raw=json.dumps(meta,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
    raw+=b' '*((-len(raw))%4)
    return struct.pack('<4sIIII',b'glTF',2,28+len(buf)+len(raw),len(raw),0x4e4f534a)+raw+struct.pack('<II',len(buf),0x004e4942)+bytes(buf)
def animated23(c,bundle):
    assert bundle['mode']=='approach'
    target=set(bundle['indices'])
    delta=np.float32(bundle['outward_ldu'])*np.float32([.0004,-.0004,-.0004])
    assert .012<np.linalg.norm(delta)<.051
    orig=asset23(c)
    m,buf=split23(orig)
    def add(k,x):
        t=np.ascontiguousarray(x,dtype='<f4').reshape(len(KEY23),-1)
        assert np.isfinite(t).all()
        i=len(m['bufferViews']);j=len(m['accessors'])
        m['bufferViews'].append(dict(buffer=0,byteOffset=len(buf),byteLength=t.nbytes))
        m['accessors'].append(dict(bufferView=i,componentType=5126,count=len(t),type=k,min=t.min(0).tolist(),max=t.max(0).tolist()))
        buf.extend(t.tobytes())
        return j
    marker=len(m['materials'])
    m['materials'].append(dict(name='Illustrated addition',doubleSided=True,
                            pbrMetallicRoughness=dict(baseColorFactor=[.97,.194,.017,1],metallicFactor=0.,roughnessFactor=.42)))
    anim=dict(name='Illustrative approach - '+' '.join(bundle['slots']),channels=[],samplers=[])
    time=add('SCALAR',KEY23)
    refs={}
    for slot in sorted(target):
        i=slot-1
        node=m['nodes'][i];origin=np.float32(node['translation'])
        end=add('VEC3',np.stack([origin+delta,origin+delta,origin,origin]))
        node['extras']['guide_membership']=True
        # Leave unrelated copies of this mesh in their original colors.
        k=node['mesh']
        if k not in refs:
            obj=deepcopy(m['meshes'][k]);obj['primitives'][0]['material']=marker
            refs[k]=len(m['meshes']);m['meshes'].append(obj)
        node['mesh']=refs[k]
        anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=i,path='translation')))
        anim['samplers'].append(dict(input=time,output=end,interpolation='LINEAR'))
    m.update(animations=[anim])
    m['extras'].update(reference_only=True,automatic_approval=False,moving=bundle['slots'],display='Orange is the selected part group. Stop position is the authored reference, not a measured photo.')
    return combined23(m,buf)
def inspect_motion23(c,data,bundle):
    m,buf=split23(data)
    assert m['extras']['moving']==bundle['slots']and not m['extras']['approved']
    assert len(m['animations'])==1 and not any(k in m for k in ('images','cameras','textures'))
    anim=m['animations'][0]
    def get(ix):
        a=m['accessors'][ix];v=m['bufferViews'][a['bufferView']]
        assert a['componentType']==5126 and a['count']==len(KEY23)and v['byteOffset']%4==0
        x=np.frombuffer(buf,'<f4',count=v['byteLength']//4,offset=v['byteOffset']).reshape(a['count'],-1)
        assert np.isfinite(x).all()and x.max(0).tolist()==a['max']and x.min(0).tolist()==a['min']
        return x
    ids=[]
    assert len(anim['channels'])==len(anim['samplers'])==len(bundle['indices'])
    for row in anim['channels']:
        track=anim['samplers'][row['sampler']]
        i=row['target']['node']
        assert row['target']['path']=='translation'and track['interpolation']=='LINEAR'
        times=get(track['input']).ravel()
        np.testing.assert_allclose(times,KEY23);assert (np.diff(times)>0).all()
        path=get(track['output'])
        node=m['nodes'][i]
        ids.append(node['extras']['slot_id'])
        np.testing.assert_array_equal(path[0],path[1]);np.testing.assert_array_equal(path[2],path[3])
        np.testing.assert_allclose(path[-1],node['translation'],atol=1e-7)
        np.testing.assert_allclose((path[0]-path[-1])*np.float32([2500.,-2500.,-2500.]),bundle['outward_ldu'],atol=.0001)
    assert ids==bundle['slots']
    for node in m['nodes']:
        prim=m['meshes'][node['mesh']]['primitives'][0]
        assert (prim['material']==len(m['materials'])-1)==(node['extras']['slot_id']in ids)
    # Re-read static geometry too, including material copies whose vertex buffers are shared.
    m.pop('animations')
    verified=checkasset23(combined23(m,buf),c)
    assert verified['slots']==len(c.rows)
    return dict(moving=ids,nodes=verified['slots'],ending=KEY23[-1],triangles=verified['triangles'],approved=False)
def save_motion23(c,q):
    key=c.key+'-'+q['slots'][0]
    data=animated23(c,q)
    dest=MOTION23/(key+'.glb')
    h=file23(dest,data)
    item=inspect_motion23(c,dest.read_bytes(),q)
    item.update(file=dest.relative_to(A23).as_posix(),sha256=h)
    return item
def allmotions23():
    t=perf_counter()
    out={};number=0
    for k,v in paths_locked23()['paths'].items():
        c=package23(k)
        good=[q for q in v if q['mode']=='approach']
        if not good:continue
        out[k]=[save_motion23(c,q)for q in good]
        number+=len(good)
        if len(out)%20==0:print('steps',len(out),'paths',number,'seconds',round(perf_counter()-t,2),flush=True)
    assert len(out)==paths_locked23()['any_direction']and number==paths_locked23()['summary']['approach']
    frozen_file(MOVES23,dict(script=sha09(A23/'motion23.py'),paths=sha09(KIND23),results=out,count=number,
       limits='Motion displayed for one selected connector group at a time. Other additions shown in their end positions. End translation checked. No verification of physical fit.'))
    print('motion files verified',number,'stages',len(out),flush=True)
if __name__=='__main__':allmotions23()
