"""Local 31146 capture intake. The only readable user inputs are the rows and filenames
explicitly placed in private/field88. No wildcard scan, network, learning or automatic upload.
Use the caller-selected groups. Nothing is written by check. The test entry never opens inbox.
"""
import csv,io,hashlib,json,re,sys,os,zipfile,warnings,struct,itertools,math
from pathlib import Path
from dataclasses import dataclass
from PIL import Image,ImageOps,ImageStat,UnidentifiedImageError
BASE=Path(__file__).resolve().parent
W=BASE.parents[1]
FIELD=BASE/'private/field88'
REL=W/'dist/Riboo-Mobile-v88'
TABLE=W/'tmp/u88/Assets/Yaneodo/Resources/Phone86/Index.bytes'
COLUMNS=['단계','자료 구분','책자 쪽','대표 부품','추천 위치 ID','가능한 위치 ID','조립 회차','실제 위치 ID','변경 종류','가림','확인']
TOKENS=('ok_a','ok_b','change_a','change_b','fixed_a','fixed_b')
PLAN={'truck-14':'T032','truck-40':'T113','truck-11':'T024','truck-16':'T039+T040+T041',
      'truck-23':'T059','truck-25':'T062','helicopter-05':'H009','helicopter-06':'H011'}
SCOPE={'first':tuple(PLAN)[:2],'extra':tuple(PLAN)[2:4],'dev':tuple(PLAN)[:4],'hold':tuple(PLAN)[4:]}
class Invalid(Exception):pass
def require(test,reason):
    if not test:raise Invalid(reason)
def locked(p,root):
    require(root.is_absolute()and p.is_relative_to(root)and p.resolve()==p and not p.is_symlink(),'external-path')
    if p.is_file():require(p.stat().st_nlink==1,'linked-file')
    return p
def private(p):return locked(p,FIELD)
def own(p,data):
    private(p)
    require(not p.exists(),'exists')
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb')as f:f.write(data)
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(data):return (json.dumps(data,sort_keys=True,indent=2,ensure_ascii=True)+'\n').encode('ascii')
def rows(b):return list(csv.reader(io.StringIO(b.decode('utf-8-sig'))))
def csv_bytes(values):
    s=io.StringIO();csv.writer(s,lineterminator='\r\n').writerows(values);return s.getvalue().encode('utf-8-sig')
@dataclass
class Group:
    key:str
    zone:str
    page:int
    part:str
    preferred:str
    allowed:dict
    names:list
    def fixed(self):
        return [self.key,self.zone,str(self.page),self.part,self.preferred,' / '.join(self.allowed)]
def catalog():
    checklist=rows(locked(REL/'Capture-31146.csv',REL).read_bytes())
    idx={v['stage']:v for v in json.loads(locked(TABLE,W/'tmp/u88').read_bytes())['items']}
    found={}
    require(len(checklist)==49,'sheet-size')
    for step,(key,ref)in enumerate(PLAN.items()):
        row=idx[key];kind,digit=key.split('-');zone='dev'if step<4 else 'hold'
        pack=checklist[1+6*step:7+6*step]
        names=['31146_'+kind+'_'+digit+'_'+token+'_01.jpg'for token in TOKENS]
        require([q[9]for q in pack]==names and all(int(q[4])==row['manual']and (('분리'in q[1])==(zone=='hold'))for q in pack),'sheet-link')
        part=pack[0][5]
        require(all(q[5]==part for q in pack),'wrong-part')
        require(not any(row['uncertain']),'proxy')
        if key=='truck-16':
            require('+'.join(row['ids'])==ref and row['parts']==['4871','3023','3023'],'assembly-group')
            allowed={ref:row['slots']}
        else:
            allowed={label:[slot]for label,slot,p in zip(row['ids'],row['slots'],row['parts'],strict=True) if p==part}
        require(ref in allowed,'no-location')
        found[key]=Group(key,zone,row['manual'],part,ref,allowed,names)
    return found
def blank(groups):
    return csv_bytes([COLUMNS]+[g.fixed()+['']*5 for g in groups.values()])
def indices(data,groups,scope,other=()):
    require(scope in SCOPE,'unknown-scope')
    require(0<len(data)<32768,'sheet-size')
    grid=rows(data)
    require(len(grid)==9 and grid[0]==COLUMNS and all(len(v)==len(COLUMNS)for v in grid),'sheet-columns')
    out={};sessions={}
    for g,row in zip(groups.values(),grid[1:],strict=True):
        require(row[:6]==g.fixed(),'fixed-fields')
        session,place,kind,blocked,signed=[s.strip()for s in row[6:]]
        if session:
            require(bool(re.fullmatch('[A-Z][0-9]',session)),'anonymous-session')
            require(sessions.setdefault(session,g.zone)==g.zone,'split-overlap')
            require((session,'hold'if g.zone=='dev'else 'dev') not in other,'archived-split-overlap')
        if g.key not in SCOPE[scope]:continue
        require(signed=='Y' and session,'unconfirmed')
        require(place in g.allowed,'target')
        choices={'missing','shift'}if g.key=='truck-11'else {'group_missing','group_shift'} if g.key=='truck-16'else {'missing'}
        require(kind in choices,'change')
        require(re.fullmatch('[VC]{6}',blocked)!=None,'visibility')
        out[g.key]=(session,place,kind,blocked)
    return out
def rgb_key(im):
    return sha(struct.pack('<II',*im.size)+im.tobytes())
def denylist():
    # Controls are excluded from learning. Never use this index for model scoring.
    out=set()
    with zipfile.ZipFile(locked(REL/'Practice-PNG.zip',REL))as z:
        for name in z.namelist():
            if not name.endswith('.png'):continue
            with Image.open(io.BytesIO(z.read(name)))as source:
                img=source.convert('RGB')
                out.add(rgb_key(img))
                for quality in (90,94,95):
                    b=io.BytesIO();img.save(b,format='JPEG',quality=quality)
                    with Image.open(io.BytesIO(b.getvalue()))as jpeg:out.add(rgb_key(jpeg.convert('RGB')))
    require(len(out)>=75,'exercise-bank')
    return out
def decode(data,controls):
    require(128<=len(data)<=24*1024*1024,'file-size')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data),formats=['JPEG'])as src:
                require(src.format=='JPEG'and src.mode in ['RGB','L'],'jpeg-only')
                require(max(src.size)<=10000 and src.width*src.height<=34000000,'pixel-limit')
                src.verify()
            with Image.open(io.BytesIO(data),formats=['JPEG'])as src:
                im=ImageOps.exif_transpose(src).convert('RGB')
                sig=rgb_key(im);require(sig not in controls,'practice')
                require(min(im.size)>=480,'small')
                # Discard EXIF/GPS, embedded thumbnail, filenames, comments, ICC and vendor payloads.
                im.thumbnail((1440,1440),Image.Resampling.LANCZOS)
                clean=Image.frombytes('RGB',im.size,im.tobytes())
    except Invalid:raise
    except (ValueError,TypeError,OverflowError,Warning,OSError,Image.DecompressionBombError,SyntaxError,IndexError,struct.error)as e:
        raise Invalid('unreadable') from None
    output=io.BytesIO();clean.save(output,format='PNG',compress_level=2)
    with Image.open(io.BytesIO(output.getvalue()))as proof:
        require(not proof.info and not proof.getexif()and proof.mode=='RGB'and proof.size==clean.size,'private-info')
    hint=clean.convert('L').resize((24,24),Image.Resampling.BOX)
    pixel=ImageStat.Stat(hint)
    issues=[]
    if pixel.mean[0]<30 or pixel.mean[0]>237:issues.append('lighting')
    if pixel.stddev[0]<13:issues.append('low-contrast')
    return clean.size,output.getvalue(),rgb_key(clean),hint.tobytes(),issues
def read_photo(g,name):
    require(name in g.names,'not-planned')
    p=private(FIELD/'inbox'/g.zone/name)
    require(p.is_file(),'missing-file')
    require(p.stat().st_size<=24*1024*1024,'file-size')
    return p.read_bytes()
def run(groups,labels,scope,loader,controls,other=None):
    records=[];pics={};errors=[];seen={};near=[];thumbs={};prior=other or {}
    for key,(session,place,kind,blocked) in indices(labels,groups,scope,prior).items():
        g=groups[key]
        for i,(name,tag)in enumerate(zip(g.names,TOKENS,strict=True)):
            put=key+'-'+tag
            try:
                size,encoded,checksum,small,hints=decode(loader(g,name),controls)
                require(checksum not in prior,'cross-run-duplicate')
                require(checksum not in seen,'same-image')
                for old,p in thumbs.items():
                    # A tiny genuine change often looks almost identical. Flag only, never relabel it.
                    if sum(abs(a-b)for a,b in zip(p,small))/len(p)<1.8:near.append((old,put))
                seen[checksum]=put;thumbs[put]=small
                expected='intact'if i<2 else kind if i<4 else 'repaired'
                obs=blocked[i]=='C'
                mark=dict(key=put,split=g.zone,stage=key,manual_page=g.page,slot_ids=place.split('+'),scene_slots=g.allowed[place],
                     reference_part=g.part,case=key+'-'+session,batch=session,view=tag[-1],status=expected,
                     occlusion=obs,visibility_review_required=obs,width=size[0],height=size[1],
                     sha256=sha(encoded),pixel_sha256=checksum,quality_notes=hints,
                     image=put+'.png',source='local-capture-confirmed-by-operator',annotation='assembly_step_and_slot_only',
                     has_pixel_mask=False,automatic_approval=False,claimed_by_app=False)
                records.append(mark);pics[put]=encoded
            except Invalid as e:errors.append((put,str(e)))
    return records,pics,errors,near
def previously():
    result={}
    # Consult only machine-generated digests, never the opposite split images or predictions.
    for name in SCOPE:
        p=private(FIELD/'ready'/name/'guard.json')
        if not p.exists():continue
        require(p.is_file()and 0<p.stat().st_size<200000,'receipt-size')
        x=json.loads(p.read_bytes())
        require(x['algorithm']=='capture-88'and x['scope']==name,'receipt')
        for code in x['digests']:
            require(re.fullmatch('[0-9a-f]{64}',code)!=None,'receipt')
            result[code]=name
        for batch in x['batches']:
            require(re.fullmatch('[A-Z][0-9]',batch)!=None,'receipt')
            result[batch,'hold'if name=='hold'else 'dev']=name
    return result
def pack(scope,records,pics,near):
    require(len(records)==len(SCOPE[scope])*6==len(pics),'partial')
    require({r['stage']for r in records}==set(SCOPE[scope]),'wrong-stages')
    dest=private(FIELD/'ready'/scope)
    require(not dest.exists(),'archive-already-exists')
    dest.mkdir(parents=True,exist_ok=False)
    for r in records:
        f=private(dest/r['image'])
        raw=pics[r['key']];require(sha(raw)==r['sha256'],'encoding')
        own(f,raw)
    own(dest/'guard.json',dump(dict(algorithm='capture-88',scope=scope,batches=sorted({r['batch']for r in records}),digests=sorted(r['pixel_sha256']for r in records))))
    # Final receipt is written last. A directory without this receipt is not a usable release.
    own(dest/'inventory.json',dump(dict(algorithm='capture-88',scope=scope,rows=records,review_pairs=near,external_transfer=False,
        training_completed=False,ready_for_label_review=True,labels_verified_by_model=False)))
def initialize(gs):
    private(FIELD)
    if FIELD.exists():require(private(FIELD/'README.md').is_file()and private(FIELD/'labels.csv').is_file(),'unexpected-folder')
    else:
        own(FIELD/'labels.csv',blank(gs))
        own(FIELD/'README.md',locked(BASE/'Field88.md',BASE).read_bytes())
        for sub in ('dev','hold'):private(FIELD/'inbox'/sub).mkdir(exist_ok=False,parents=True)
    print('8 groups / 48 planned captures. No photos read.')
def cli(args):
    gs=catalog()
    if args==['init']:initialize(gs);return
    require(len(args)==2 and args[0]in ('check','stage')and args[1]in SCOPE,'check|stage first|extra|dev|hold')
    op,scope=args
    labels=private(FIELD/'labels.csv')
    require(labels.is_file()and labels.stat().st_size<32768,'labels')
    prior=previously()
    items,pics,errors,near=run(gs,labels.read_bytes(),scope,read_photo,denylist(),prior)
    print('checked',scope,'readable',len(items),'errors',len(errors),'possible repeats',len(near),flush=True)
    for key,e in errors:print(key,e)
    for row in items:
        if row['quality_notes']or row['occlusion']:print('review',row['key'],*row['quality_notes'],'occluded'if row['occlusion']else '')
    for pair in near:print('compare',*pair)
    require(not errors,'unready')
    if op=='stage':
        pack(scope,items,pics,near)
        print('Saved only local annotation-review inputs. No training or network.')
if __name__=='__main__':
    try:cli(sys.argv[1:])
    except Invalid as exc:print('Stopped',str(exc));sys.exit(2)
    except (OSError,UnicodeError,csv.Error,ValueError,KeyError,TypeError,IndexError):print('Stopped. Check local input format.');sys.exit(3)
