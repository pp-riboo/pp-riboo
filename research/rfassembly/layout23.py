"""Independent placements for the 31146 main build. Not an official OMR. All coordinates in LDraw units."""
from omrshape10 import local,extract_local,mesh_of,Embedded,library
from manual19 import step19,guide19,STAGE19,BODY19
from source10 import P,sha09,frozen_file,read09
from connect23 import *
from collections import Counter,defaultdict
from types import SimpleNamespace
import itertools,math,numpy as np,cv2,re
def R23(axis,angle):
    i='xyz'.index(axis)
    a=(i+1)%3;b=(i+2)%3
    c=math.cos(math.radians(angle));s=math.sin(math.radians(angle))
    r=np.eye(3)
    r[a,a]=r[b,b]=c;r[a,b]=-s;r[b,a]=s
    return r.round(10)
def xyz23(x,y,z):
    a=np.array([x,y,z],dtype='d').T
    np.testing.assert_allclose(a@a.T,np.eye(3),atol=1e-7)
    assert abs(np.linalg.det(a)-1.)<1e-7
    return a
def X23(a):return R23('x',a)
def Y23(a):return R23('y',a)
def Z23(a):return R23('z',a)
def pin23():
    # Local visual proxy only. 4600 is an alternate catalog identifier but pins on 67687 have a different cut.
    # Keep 4600 plate footprint; replace the two old 2-fillets pin primitives by centre-hole profiles.
    out=[]
    for row in Embedded().lines('4600.dat'):
        if row.endswith(' wpin2.dat')and row.startswith('1 '):
            sign=1 if float(row.split()[2])>0 else -1
            out.append(f'1 16 {sign*26} 5 0 0 {-sign} 0 1 0 0 0 0 {sign} wpin5a.dat')
            out.append(f'1 16 {sign*22} 5 0 0 {-sign*4} 0 1 0 0 0 0 {sign} wpin5e.dat')
        elif row and row[0]in '12345':out.append(row)
    lines=['0 Project visual proxy wheel holder','0 Name: 67687.dat','0 BFC CERTIFY CCW',*out]
    return extract_local('67687.dat',{'67687.dat':lines})
@lru_cache(None)
def raw23(name):
    if name=='66897.dat':
        f=BODY19/'66897.dat'
        assert not f.is_symlink()and sha09(f)=='dbbff3a3021f8cfa1225b0581a6e865829f166339bb42e86df76445d1229d0bf'
        out=extract_local(name,{name:f.read_text(encoding='utf8').splitlines()})
    elif name=='67687.dat':out=pin23()
    else:out=local(name)
    assert len(out[1])and np.isfinite(out[0]).all()
    return out
def meta23(key):
    return step19(key)
class Model23:
    def __init__(self,section):
        assert section in ('helicopter','truck')
        self.section=section;self.all=[];self.q=Counter()
    def add(self,n,k,x,y,z,r=0,*,c=None,group=None,join=None,units='stud',note=None,fix=None):
        """x and z in stud pitches and y in plate thicknesses or use units='ldu'. Optional color disambiguates equal geometry."""
        key=f'{self.section}-{n:02}'
        src=meta23(key);k=str(k)
        options=[i for i in src['items']if i['part']==k and (c is None or i['ldraw_color']==c)]
        assert len(options)==1,(key,k,c,len(options))
        entry=options[0];el=entry['element']
        self.q[key,el]+=1
        assert self.q[key,el]<=entry['qty'],(key,k)
        assert units in ['stud','ldu']
        pos=np.array([x,y,z],'d')*([20,8,20]if units=='stud'else[1,1,1])
        rot=Y23(r)if np.isscalar(r)else np.float64(r)
        xyz23(*rot.T)
        assert np.isfinite(pos).all()and np.max(abs(pos))<2000
        slot=len(self.all)+1
        rec=dict(id=slot,design=k+'.dat',part=k,element=el,official=entry['design'],color=entry['ldraw_color'],
            center=pos.round(6).tolist(),rot=rot.reshape(9).round(9).tolist(),module=group or self.section,
            key=key,step=n,page=src['pages'][0],joined_on=join or n,
            source='proxy'if k=='67687'else'tracker'if k=='66897'else'ldraw')
        if note:rec['caution']=note
        if fix:rec['guide']=fix
        self.all.append(rec)
        return slot
    def confirm(self,n):
        expected=Counter()
        for j in range(1,n+1):
            key=f'{self.section}-{j:02}'
            for row in meta23(key)['items']:expected[key,row['element']]=row['qty']
        assert self.q==expected,(self.q-expected,expected-self.q)
        assert [r['step']for r in self.all]==sorted(r['step']for r in self.all)
        assert all(r['joined_on']>=r['step']for r in self.all)
        unique={(r['design'],*r['center'],*r['rot'])for r in self.all}
        assert len(unique)==len(self.all)
        return self
    def active(self,n):
        # Assembly-in-progress may have several disjoint pieces. Return the currently pictured module.
        chosen=[q for q in self.all if q['step']<=n]
        if self.section=='truck'and 42<=n<63:chosen=[q for q in chosen if q['step']>=42]
        groups={r['module']for r in chosen if r['step']==n and r['joined_on']>n}
        if groups:return [q for q in chosen if q['module']in groups]
        return [q for q in chosen if q['joined_on']<=n]
def build23(rows,digest=None):
    parts={k:raw23(k)for k in sorted({r['design']for r in rows})}
    data,mid,length,_=mesh_of(rows,digest,parts)
    return data,mid,length,digest
def bbox23(row):
    v,t=raw23(row['design'])
    a=v@np.float64(row['rot']).reshape(3,3).T+row['center']
    return a.min(0),a.max(0)
def case23(rows,n,section):
    data,center,diag,fp=build23(rows)
    reflect=np.float32([-1,1,1])
    shape=[(i,k,s,v*reflect,t,c)for i,k,s,v,t,c in data]
    current=[j for j,r in enumerate(rows,1)if r['step']==n or r['joined_on']==n]
    return SimpleNamespace(key=f'{section}-{n:02}',header=dict(set='31146',module=section,manual_step=n),
      geometry=(shape,center*reflect,diag,fp),rows=rows,ids=[f'{section}-{r["id"]}'for r in rows],current=current)
def ext23():
    for k in sorted(set(r['part']for r in guide19()['catalog'].values())):
        try:
            a,b=raw23(k+'.dat')
            if k in ['67687','66897']:print(k,len(b),a.min(0),a.max(0))
        except Exception as e:print('miss',k,str(e)[:96])
if __name__=='__main__':ext23()
