"""Manual 10696 Bestie Bot, transcribed by inspection. Reference geometry only, no OMR or learned weights."""
from source10 import *
from pathlib import PurePosixPath
import sys,zipfile,math
sys.path.insert(0,str(R.parent/'tools'))
from omr_import import Importer,safe_name
import generate as gen
BOT=T/'bestie'/'geometry'
LIB=R/'body31146/private/complete.zip'
PDF=T/'10696-bestie.pdf'
def inputs():
    assert sha09(PDF)=='01ebf39d3c94dad924693002441e4885059d5cf9ba407ad41d6941de9e356bf0'
    assert sha09(LIB)=='5aa29ab0e89f8956922eb3ccee8bdc98b99c1b51f2766ca3419315b9ad210241'
class ReadLibrary(Importer):
    def __init__(self,model,lib):
        self.zip=lib
        self.idx={n.lower():n for n in lib.namelist()}
        super().__init__(model,BOT)
        for s in lib.read(self.idx['ldraw/ldconfig.ldr']).decode('utf8').splitlines():
            m=re.search(r'CODE\s+(\d+)\s+VALUE\s+#([0-9a-fA-F]{6})',s)
            if m:self.palette[m[1]]=[int(m[2][i:i+2],16)/255 for i in (0,2,4)]
    def lines(self,name):
        name=safe_name(name)
        if name in self.sections:return self.sections[name]
        for folder in ('parts/','p/'):
            path='ldraw/'+folder+name
            if path in self.idx:
                raw=self.zip.read(self.idx[path])
                self.hashes[name]=hashlib.sha256(raw).hexdigest()
                return raw.decode('utf-8-sig').splitlines()
        raise ValueError('missing library component '+name)
I=np.eye(3,dtype='i')
TURN=np.int32([[0,0,1],[0,1,0],[-1,0,0]])
FRONT=np.int32([[1,0,0],[0,0,1],[0,-1,0]])
def recipe():
    rows=[]
    def part(step,code,color,x,y,z,rot=I):
        assert np.array_equal(rot@rot.T,I) and round(np.linalg.det(rot))==1
        rows.append(dict(number=len(rows)+1,step=step,section='body'if step<=10 else 'head',file=str(code)+'.dat',
            color=color,position=[x,y,z],rotation=rot.flatten().tolist(),pdf_page=3+(step-1)//2))
    part(1,3031,1,0,0,0)
    for x in [-30,30]:part(2,3004,321,x,-24,0,TURN)
    part(3,3020,71,0,-32,0)
    for x in [-30,30]:part(4,3004,321,x,-56,0,TURN)
    part(4,3004,321,0,-56,-10)
    for x in [-10,10]:part(5,4070,72,x,-56,10,TURN@TURN)
    part(6,'3023b',4,0,-64,-10)
    for s in [-1,1]:part(6,6091,322,s*30,-72,-10,TURN if s<0 else TURN.T)
    part(7,3710,71,0,-64,10)
    part(8,6141,36,-10,-46,24,FRONT)
    part(8,6141,14,10,-46,24,FRONT)
    part(9,3020,15,0,-72,0)
    part(10,3680,4,0,-80,0)
    part(10,3679,71,0,-80,0)
    # Steps 11-17 are a NEW object in the instructions. The nominal neck is joined in 18.
    part(11,3020,15,0,-88,0)
    for s in [-1,1]:part(12,4070,2,s*30,-112,-10,TURN if s<0 else TURN.T)
    part(12,3004,321,0,-112,-10)
    for s in [-1,1]:part(13,6141,15,s*44,-102,-10,(TURN.T if s<0 else TURN)@FRONT)
    for x in [-30,-10,10,30]:part(14,87087,321,x,-112,10,TURN@TURN)
    part(15,3020,71,0,-120,0)
    part(16,'2412b',71,0,-102,28,FRONT)
    # Rotate the eye tile on the stud so the printed upper semicircle matches page 10.
    for x in [-30,30]:part(16,'98138p0b',15,x,-102,28,FRONT@TURN@TURN)
    part(17,'3062b',72,10,-144,-10)
    part(17,6141,36,10,-152,-10)
    return rows
def steps():
    rows=recipe()
    counts=[1,2,1,3,2,3,1,2,1,2,1,3,2,4,1,3,2,0]
    out=[]
    for k in range(1,19):
        active=[r['number']for r in rows if r['step']<=k and (k==18 or (k<=10)==(r['step']<=10))]
        change=[r['number']for r in rows if k==r['step']]
        assert len(change)==counts[k-1]
        out.append(dict(step=k,active=active,add=change,page=(k-1)//2+3,action='join' if k==18 else 'start_head'if k==11 else 'build'))
    assert len(rows)==sum(counts)
    return out
def write_model():
    BOT.mkdir(exist_ok=True,parents=True)
    inputs()
    p=BOT/'10696-reference.ldr'
    desc=['0 10696 Bestie Bot - local manual transcription','0 // Scope: static nominal pose. See steps.json for active subassembly.']
    for r in recipe():
        if r['step']>1 and recipe()[r['number']-2]['step']!=r['step']:desc.append('0 STEP')
        desc.append('1 '+' '.join(map(str,[r['color'],*r['position'],*r['rotation'],r['file']])))
    result='\n'.join(desc)+'\n'
    if not p.exists():
        with p.open('x',encoding='ascii',newline='\n')as w:w.write(result)
    assert p.read_text()==result
    allparts=[]
    with zipfile.ZipFile(LIB)as lib:
        parser=ReadLibrary(p,lib)
        sysout=parser.convert('bestie-10696')
        for i,(d,r)in enumerate(zip(sysout['parts'],recipe(),strict=True)):
            assert d['part_file']==r['file']
            center=np.array(d['vertices'],dtype='f').reshape(-1,3)
            # Our pose engine looks down the negative Z axis, the manual uses positive Z at the front.
            center[:,2]*=-1
            tri=np.array(d['triangles'],dtype='i').reshape(-1,3)[::2].copy()
            col=np.float32(d['base_color'][:3])*255
            face_inks=np.float32([parser.palette.get(str(k),d['base_color'][:3])for k in d['colors'][::2]])*255
            assert len(tri)==len(face_inks) and np.isfinite(center).all()
            mesh=BOT/f'piece-{i+1:02}.npz'
            bundle=dict(v=center,t=tri,c=col,ink=face_inks)
            if not mesh.exists():
                with mesh.open('xb')as out:np.savez_compressed(out,**bundle)
            with np.load(mesh,allow_pickle=False)as g:assert all(np.array_equal(g[k],v)for k,v in bundle.items())
            allparts.append([r['number'],sha09(mesh)])
    frozen_file(BOT/'steps.json',dict(parts=recipe(),steps=steps(),source=sha09(PDF),model=sha09(p),data=allparts,
        source_url='https://www.lego.com/cdn/cs/set/assets/blt436789bf218833a9/LEGO_Classic_10696_Medium_Creative_Brick_Box_Building_Instruction_Bestie_Bot_1.pdf',
        interpretation='Manual transcription with local LDraw geometry. No claim of exact printed decal, material, or required final head rotation. Static neutral turntable. Not an official OMR release.',
        library=sha09(LIB),dependencies=sysout['dependency_sha256'],source_of_geometry='https://library.ldraw.org/updates/complete.zip'))
    print(len(recipe()),'pieces in',len(steps()),'steps, dependencies',len(sysout['dependency_sha256']),flush=True)
@lru_cache(40)
def get_piece(i):
    src=BOT/f'piece-{i:02}.npz'
    assert sha09(src)==dict(read09(BOT/'steps.json')['data'])[i]
    with np.load(src,allow_pickle=False)as d:return dict(d)
def part_list(step,angle=0.):
    active=steps()[step-1]['active'];out=[]
    for j,i in enumerate(active):
        item=get_piece(i)
        v=item['v'].copy();meta=recipe()[i-1]
        if step==18 and meta['section']=='head' and angle:
            a=math.radians(angle);v[:,[0,2]]=v[:,[0,2]]@np.float32([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]])
        out.append((j+1,'B%02d'%i,meta['file'],v,item['t'],item['c']))
    points=np.concatenate([p[3]for p in out])
    return out,np.float32((points.max(0)+points.min(0))*.5),np.linalg.norm(np.ptp(points,axis=0)),sha09(BOT/'steps.json')
if __name__=='__main__':write_model()
