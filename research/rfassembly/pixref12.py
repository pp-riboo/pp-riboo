"""Decompose only the canonical fully assembled, anonymous OBJ. No assumptions about a defective state."""
from source10 import A,R,P,frozen_file,read09,sha09,np
from omrshape10 import local,LIB
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from functools import lru_cache
import hashlib,json
HOME12=P/'v12'
CAD12=HOME12/'reference'
BASE12=R/'external_v18'
REV12='86a3ca0ada507a52fa5879296fd5e4aa4d3fe9cf'
KEYS12='3001 3002 3003 3004 3005 3006 3007 3008 3009 3010 3622 3031 3020 3021 3022 3023b 3024 3032 3033 3034 3035 3036 3037 3038 3958 3795 3460 3710 3623 6141 3062b 2456 3941 6143 3030 3028 3039 3298 3040b 3660 3665 3044b 3069b 3070b 3176 2454 2445 4477 3666 2431 4095 63965'.split()
@lru_cache(4)
def original12(n):
    if n not in (1,2,3,4):raise ValueError('unregistered CAD')
    idx=read09(BASE12/'source/PIXIE-dataset-tree.json')
    assert idx['sha']==REV12
    key=f'dataset/model{n}/model{n}.obj'
    fp=BASE12/'public/pixie'/key
    blob=fp.read_bytes()
    assert hashlib.sha1(f'blob {len(blob)}\0'.encode()+blob).hexdigest()==next(x['sha']for x in idx['tree']if x['path']==key)
    lines=blob.decode('ascii').splitlines()
    points=np.float64([r.split()[1:4] for r in lines if r.startswith('v ')])*1000
    faces=np.int32([[int(p.split('/')[0])-1 for p in r.split()[1:]]for r in lines if r.startswith('f ')])
    assert faces.shape[1]==3 and faces.min()>=0 and faces.max()<len(points)
    return points,faces,sha09(fp)
def rows12():
    # The public exporter orders 3D faces by primitive, then by installation. Compare candidate contiguous
    # spans of the length of a local part, then require a bidirectional metric surface check.
    for code in KEYS12:
        v,t=local(code+'.dat')
        xyz=v[t].reshape(-1,3).astype('d')*.4
        sizes=[len(t)]
        # The older wedge has the same exterior and a different triangulation of the underside.
        if code=='3039':sizes.append(320)
        for span in sizes:yield code,xyz,span,np.sort(np.ptp(xyz,axis=0))
def register12(query,template,legacy):
    # Source axes are in millimetres with Z up. Only the 24 proper rotations of a cube are considered.
    values=[]
    qtree=cKDTree(query)
    for i,m in enumerate(Rotation.create_group('O').as_matrix().round()):
        span=np.ptp(template,axis=0)@np.abs(m)
        if not np.allclose(np.ptp(query,axis=0),span,atol=.002):continue
        g=template@m
        shift=query.min(0)-g.min(0)
        q=g+shift
        e=qtree.query(q)[0]
        f=cKDTree(q).query(query)[0]
        best=float(max(e.max(),f.max()))
        support=float(min((e<.01).mean(),(f<.01).mean()))
        if best>.01 and not(legacy and support>.69):continue
        values.append((best,-support,i,shift,m.T))
    if not values:return
    d,s,_,offset,rotation=min(values,key=lambda v:v[:3])
    return dict(center_mm=offset.round(4).tolist(),rotation=rotation.astype(int).flatten().tolist(),
        matching_rotations=len(values),max_vertex_residual_mm=round(d,7),vertex_recall=round(-s,7),
        quality='shape_suggestion'if d>.01 else 'matching_vertex_set')
@lru_cache(1)
def catalogue12():return list(rows12())
def infer12(n):
    x,t,digest=original12(n)
    whole=x[t];found={0:[]}
    for i in range(len(t)):
        if i not in found:continue
        for code,vertices,span,ext in catalogue12():
            stop=i+span
            if stop>len(t):continue
            piece=whole[i:stop].reshape(-1,3)
            if not np.allclose(np.sort(np.ptp(piece,axis=0)),ext,atol=.002):continue
            info=register12(piece,vertices,code=='3039'and span==320)
            if info is None:continue
            row=dict(design=code+'.dat',start=i,end=stop,slot=len(found[i])+1,**info)
            if stop in found and found[stop][-1]['design']!=row['design']:raise ValueError('ambiguous design')
            found[stop]=found[i]+[row]
    if len(t)not in found:raise ValueError('incomplete CAD')
    return dict(source=digest,faces=len(t),placements=found[len(t)])
def prepare12():
    pieces={str(n):infer12(n) for n in range(1,5)}
    file=CAD12/'presplit.json'
    data=dict(cad=pieces,library=sha09(LIB),origin=REV12,code=sha09(A/'pixref12.py'),
        note='Only reference OBJ geometry. LDraw equivalents are inferred, not official part labels. Slot order is mesh order, not instruction order. Wedge suggestions have a different underside. No defective mesh at inference.')
    frozen_file(file,data)
    for n,p in pieces.items():
        clean=[t for t in p['placements'] if t['quality']=='matching_vertex_set']
        approx=[t for t in p['placements'] if t not in clean]
        print(n,len(p['placements']),p['faces'],len(clean),round(max(x['max_vertex_residual_mm']for x in clean),5),
              [(t['design'],round(t['vertex_recall'],4))for t in approx],flush=True)
@lru_cache(1)
def ref12():
    record=read09(CAD12/'presplit.json')
    assert sha09(A/'pixref12.py')==record['code']and sha09(LIB)==record['library']
    assert all(rec['source']==original12(int(n))[2]for n,rec in record['cad'].items())
    return record['cad']
def oriented12(n):
    x,t,h=original12(n)
    # Original object surface, untouched. No borrowed colors or edits, no reorientation from an answer.
    v=np.float32(x[:,[0,2,1]])*np.float32([.001,.001,-.001])
    slots=ref12()[str(n)]['placements']
    parts=[];rows=[]
    for row in slots:
        i=row['slot']
        face=t[row['start']:row['end']]
        ids,ix=np.unique(face,return_inverse=True)
        parts.append((i,f'Q{i:02}',row['design'],v[ids],np.int32(ix.reshape(-1,3)),np.float32([160,165,169])))
        rows.append(dict(design=row['design'],color=71))
    return (parts,.5*(v.max(0)+v.min(0)),float(np.linalg.norm(np.ptp(v,0))),h),rows
if __name__=='__main__':prepare12()
