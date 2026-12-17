"""Reference-only LDraw trays, grouped and spaced for each 31146 callout. No frame from a PDF or photo is embedded."""
from manual19 import *
from scene14 import asset14,validate14
from types import SimpleNamespace
import struct,math
TRAYS19=HOME19/'trays'
REPORT19=HOME19/'trays.json'
@lru_cache(1)
def components19():
    z=read09(DEF19);out={}
    with np.load(NP19,allow_pickle=False)as data:
        for k,m in z['parts'].items():
            v=data[k+'_v'];i=data[k+'_i']
            assert v.ndim==i.ndim==2 and v.shape[1]==i.shape[1]==3
            assert np.isfinite(v).all()and i.min()>=0 and i.max()<len(v)and len(i)==m['triangles']
            np.testing.assert_allclose(np.ptp(v,axis=0)*1000,m['dimensions_mm'],atol=.006)
            # Existing Blender mesh in metres with Z up -> rendering convention for asset14.
            out[k]=(np.ascontiguousarray(v[:,[0,2,1]]*[-1.,1.,-1.],dtype='f'),np.ascontiguousarray(i[:,[0,2,1]],dtype='i'))
    return out
def tray19(key):
    stage=step19(key)
    if stage['status']not in ('partial_tray','tray'):raise ValueError('no source geometry')
    objects=components19()
    visible=[p for p in stage['items']if p['mesh']]
    assert visible
    rows=[];blocks=[];ids=[];bounds=[]
    offset=0.
    for spec in visible:
        part=spec['part'];verts,faces=objects[part]
        w,h,d=np.ptp(verts,axis=0)
        tint=np.array(list(bytes.fromhex(spec['rgb'])),dtype='u1')
        count=spec['qty']
        for j in range(count):
            n=len(rows)+1
            shift=np.float32([-(offset+.5*w),h*.5,(j-.5*(count-1))*(d+.008)])
            xyz=verts-.5*(verts.min(0)+verts.max(0))+shift
            lo,hi=xyz.min(0),xyz.max(0)
            for prevlo,prevhi in bounds:assert ((hi<prevlo-.001)|(lo>prevhi+.001)).any()
            bounds.append((lo,hi))
            blocks.append((n,part,spec['mesh'],xyz,faces,tint))
            ids.append(key+'-'+spec['element']+'-'+str(j+1))
            rows.append(dict(design=spec['mesh'],page=stage['pages'][0],step=stage['manual_step'],element=spec['element'],catalog_id=spec['part'],display_color=spec['color_name']))
        offset+=float(w)+.012
    lo,hi=np.min([p[0]for p in bounds],0),np.max([p[1]for p in bounds],0)
    geo=(blocks,(lo+hi)*.5,np.linalg.norm(hi-lo),None)
    return SimpleNamespace(key=key,rows=rows,ids=ids,geometry=geo,current=list(range(1,len(rows)+1)),stage=stage,header={'set':'31146'})
def annotate19(content,c):
    n=struct.unpack_from('<I',content,12)[0]
    info=json.loads(content[20:20+n]);tail=content[20+n:]
    info['asset']['generator']='Riboo Local Reference 19'
    info['asset']['extras']['model']='Independent parts tray. Spacing for display only. Not assembly placements. Approximate opaque colors. Local use.'
    info['extras'].update(display='Parts to prepare. Poses for inspection only.',step=c.key,position_verified=False,
        reference_links=c.stage['sources'],unavailable=c.stage['unresolved'])
    for node,row in zip(info['nodes'],c.rows,strict=True):
        node['extras'].update(element=row['element'],catalog_id=row['catalog_id'],color=row['display_color'])
        node['name']=row['element']+' • '+row['catalog_id']+' • '+row['display_color']
    z=json.dumps(info,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('utf8')
    z+=b' '*((-len(z))%4)
    return struct.pack('<4sIIII',b'glTF',2,20+len(z)+len(tail),len(z),0x4e4f534a)+z+tail
def inspect19(raw,case):
    q=validate14(raw,case)
    n=struct.unpack_from('<I',raw,12)[0]
    info=json.loads(raw[20:20+n])
    assert info['extras']['step']==case.key and info['extras']['unavailable']==case.stage['unresolved']
    assert not (q['animation']or info['extras']['approved']or info['extras']['position_verified'])
    assert not any(k in info for k in ('images','cameras','textures','animations'))
    assert 'uri'not in info['buffers'][0]
    keys=Counter(r['extras']['element']for r in info['nodes'])
    assert keys=={r['element']:r['qty']for r in case.stage['items']if r['mesh']}
    return q
def export19(key):
    case=tray19(key)
    raw=annotate19(asset14(case),case)
    rec=inspect19(raw,case)
    TRAYS19.mkdir(exist_ok=True)
    p=TRAYS19/(key+'.glb')
    write19(p,raw,TRAYS19)
    assert rec==inspect19(p.read_bytes(),case)
    return dict(file=p.relative_to(A).as_posix(),sha256=sha09(p),omitted=case.stage['unresolved'],**rec)
def run19tray():
    r=guide19()
    d={key:export19(key)for key,v in r['steps'].items()if v['status']in ('tray','partial_tray')}
    assert len(d)==89 and sum(v['slots']for v in d.values())==265
    frozen_file(REPORT19,dict(program=sha09(A/'tray19.py'),source=sha09(STAGE19),contains_assembly=False,steps=d))
    print('trays',len(d),'piece copies',sum(v['slots']for v in d.values()),'triangles',sum(v['triangles']for v in d.values()),'bytes',sum(v['byte_length']for v in d.values()))
if __name__=='__main__':run19tray()
