"""Local, opt-in field check with the frozen phone model. Never opens an inbox.
Controls are never promoted to observations. Does not train or upload.
"""
from pathlib import Path
import io,json,zipfile,sys,re,os
from collections import Counter
from functools import lru_cache
from PIL import Image
import numpy as np
import intake88 as src
from intake88 import require,Invalid,FIELD,private,sha,SCOPE,TOKENS
BASE=src.BASE
ROOT=BASE/'private/v84'
LOCK=ROOT/'phone-locked.json'
APK='34e283f77d99a5c2980e41dec5a927dc682bdbea754091929803d1155a603e98'
def safe(path,limit):
    private(path)
    require(path.is_file()and 0<path.stat().st_size<=limit,'missing-or-size')
    return path.read_bytes()
def decode_image(payload,row):
    require(sha(payload)==row['sha256'],'image-hash')
    with Image.open(io.BytesIO(payload),formats=['PNG'])as im:
        require(im.format=='PNG'and im.mode=='RGB'and 48<=min(im.size)and max(im.size)<=1440
                and im.size==(row['width'],row['height']),'pixels')
        im.load()
        require(not im.info and not im.getexif()and src.rgb_key(im)==row['pixel_sha256'],'image-metadata')
        return np.asarray(im).copy()
def validate(name,doc,receipt,open_one):
    """Verify every allowed value before opening expected images. Never follow a label-supplied path."""
    require(name in SCOPE and doc['algorithm']==receipt['algorithm']=='capture-88' and receipt['scope']==doc['scope']==name,'wrong-set')
    require(doc['external_transfer']is False and doc['training_completed']is False and doc['ready_for_label_review']is True,'not-intake')
    groups=src.catalog()
    manifest=json.loads(src.locked(src.TABLE,src.W/'tmp/u88').read_bytes())
    table={r['stage']:r for r in manifest['items']}
    entries=doc['rows'];require(len(entries)==6*len(SCOPE[name]),'incomplete')
    approved=set();sessions=set();data=[]
    for j,stage in enumerate(SCOPE[name]):
        g=groups[stage]
        block=entries[6*j:6*j+6]
        place='+'.join(block[0]['slot_ids'])
        session=block[0]['batch']
        require(re.fullmatch('[A-Z][0-9]',session)and place in g.allowed,'annotation')
        sessions.add(session)
        kind=block[2]['status']
        require(kind in ({'missing','shift'} if stage=='truck-11'else {'group_missing','group_shift'}if stage=='truck-16'else {'missing'}),'change')
        for i,(token,row) in enumerate(zip(TOKENS,block,strict=True)):
            key=stage+'-'+token
            require(row['key']==key and row['stage']==stage and row['split']==g.zone and row['view']==token[-1]
                 and row['image']==key+'.png' and row['manual_page']==g.page and row['reference_part']==g.part,'row')
            require(row['slot_ids']==place.split('+') and row['scene_slots']==g.allowed[place]and row['batch']==session
                 and row['case']==stage+'-'+session and row['status']==('intact'if i<2 else 'repaired'if i>3 else kind),'label')
            require(row['source']=='local-capture-confirmed-by-operator'and row['annotation']=='assembly_step_and_slot_only'
                 and row['has_pixel_mask'] is False and row['automatic_approval']is False and row['claimed_by_app']is False
                 and isinstance(row['occlusion'],bool),'type')
            require(re.fullmatch('[0-9a-f]{64}',row['pixel_sha256'])and row['pixel_sha256']not in approved,'duplicate')
            approved.add(row['pixel_sha256'])
        data.append((stage,table[stage],block))
    require(sorted(approved)==receipt['digests'] and sorted(sessions)==receipt['batches'],'receipt')
    pairs=doc['review_pairs']
    keys={r['key']for r in entries}
    require(isinstance(pairs,list)and all(len(p)==2 and set(p)<=keys for p in pairs),'review')
    # Keep no full-resolution image book in memory. Read each stage, guard it, then infer.
    for stage,ref,block in data:
        images=[decode_image(open_one(stage+'-'+token+'.png'),row) for token,row in zip(TOKENS,block,strict=True)]
        yield stage,ref,block,images
def read_scope(name):
    require(name in SCOPE,'scope')
    src.previously() # validate only the anonymous receipts
    root=private(FIELD/'ready'/name)
    doc=json.loads(safe(root/'inventory.json',180000))
    receipt=json.loads(safe(root/'guard.json',32768))
    for alt in SCOPE:
        if alt==name:continue
        f=private(FIELD/'ready'/alt/'guard.json')
        if not f.exists():continue
        old=json.loads(safe(f,32768))
        require(not set(receipt['digests'])&set(old['digests']),'cross-duplicate')
        if (alt=='hold')!=(name=='hold'):
            require(not set(receipt['batches'])&set(old['batches']),'assembly-overlap')
    return validate(name,doc,receipt,lambda f:safe(root/f,9*1024*1024)),len(doc['review_pairs'])
def defaults():
    require(sys.flags.optimize==0,'assertions-required')
    for key in ['HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY','DO_NOT_TRACK']:
        os.environ[key]='1'
    os.environ['WANDB_MODE']='disabled'
    os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='1'
@lru_cache(1)
def engine():
    defaults()
    from release86 import check86,init82,Preview86
    receipt=json.loads(src.locked(LOCK,BASE).read_bytes())
    require(receipt['android']['Selected86']=='52c686de75d8a67bb9fcd39f1e0a6e3924e5a99bf25be389a4c76107ad99920b'
        and receipt['android']['Mask84']=='ad3733bb7f08ca1656f3b6a2bc8d9411f4feb9975f274835e31cfb118b89ac4a'
        and receipt['code']['host']=='85de7b8c8a0f3db813d594b1f0e90950b1ff0bcd60ae45b790a238668deaf247'
        and receipt['code']['arm64-v8a']=='276385a3fd01cc6c5c67b343998135741a77b84ce8fd1c6aae0ee45cbc548618'
        and receipt['cut']==.9136403 and not receipt['average'],'model-version')
    init82();check86()
    e=Preview86()
    require(e.cut==receipt['cut']and not e.average,'model-config')
    return e
@lru_cache(2)
def deck(section):
    from release86 import atlas84,family86
    require(section in ('truck','helicopter'),'unknown-chapter')
    return {k:atlas84(k)for k in sorted(family86(section+'-01'))}
def picture(rgb,mode):
    from pose84 import source84
    require(mode in ('album','center'),'view')
    if mode=='center':
        h,w=rgb.shape[:2];size=min(h,w);y=h-size-(h-size)//2;x=(w-size)//2
        rgb=rgb[y:y+size,x:x+size]
    return source84(rgb,384)
def single(e,chapter,image,stage,ref,prior=-1,search=True):
    # The true step is not an argument to the lookup. Stage-conditioned inspection
    # below is evaluated independently as if the page had already been selected.
    candidates=e.lookup(chapter,image,deck(chapter))['options']if search else []
    reading=e.look(stage,image,prior)
    require(list(abs(reading.slots))==ref['slots']and reading.focus<len(ref['slots']),'table-mismatch')
    if prior>=0:require(prior==reading.focus,'unexpected-slot')
    loc=ref['ids'][reading.focus]if reading.focus>=0 else ''
    return dict(state=reading.status,index=reading.focus,location=loc,options=candidates,visible=int(reading.result[2]))
def predict(stage,ref,images,mode):
    """Only RGB, selected chapter/page and expected CAD are visible here."""
    require(len(images)==6 and stage==ref['stage'],'count')
    e=engine();chapter=stage.split('-')[0]
    frames=[picture(x,mode)for x in images]
    require(len({sha(im.tobytes())for im in frames})==6,'identical-processed-view')
    answers=[single(e,chapter,frame,stage,ref)for frame in frames]
    for view in range(2):
        changed=answers[view+2]
        prior=changed['index']
        if changed['state']!='REVIEW' or prior<0:continue
        answers[4+view]['follow']=single(e,chapter,frames[4+view],stage,ref,prior,False)
    return answers
def report(stage,labels,results):
    require(len(results)==len(labels)==6,'inputs')
    counts=Counter();lines=[]
    for i,(row,answer)in enumerate(zip(labels,results,strict=True)):
        clean=i<2;fixed=i>=4;alert=answer['state']=='REVIEW'
        require(answer['state']in ('HOLD','QUIET','REVIEW'),'result')
        s=row['slot_ids']
        if clean or fixed:
            key='normal' if clean else 'restored'
            counts[key]+=1;counts[key+'_fp']+=int(alert);counts[key+'_hold']+=int(answer['state']=='HOLD')
        else:
            group=len(s)>1
            covered=row['occlusion']
            on=alert and answer['location']in s
            counts['changes']+=1;counts['alerts']+=int(alert)
            counts['slot_or_group']+=int(on);counts['other_slot']+=int(alert and not on)
            counts['change_quiet']+=int(answer['state']=='QUIET');counts['change_hold']+=int(answer['state']=='HOLD')
            counts['covered_change']+=int(covered);counts['covered_alert']+=int(covered and alert)
            if not covered:
                kind='group' if group else 'individual'
                counts['visible_'+kind]+=1;counts[kind+'_hit']+=int(on)
        counts['photos']+=1;counts['first']+=int(answer['options'][:1]==[stage]);counts['top3']+=int(stage in answer['options'])
        again=answer.get('follow')
        if again:
            require(fixed and results[i-2]['state']=='REVIEW'and results[i-2]['location']==again['location'],'invalid-recheck')
            counts['rechecked']+=1
            cleared=again['state']in ('CLEARED','PARTIAL')
            on=again['location']in s
            visible=not row['occlusion'] and not labels[i-2]['occlusion']
            counts['same_slot_clear']+=int(on and visible and cleared)
            counts['same_slot_all_clear']+=int(on and visible and again['state']=='CLEARED')
            counts['wrong_then_clear']+=int(not on and cleared)
            counts['obscured_then_clear']+=int(on and not visible and cleared)
        lines.append([stage,row['view'],row['status'],int(row['occlusion']),'+'.join(s) if not(clean or fixed)else'',
            answer['state'],answer['location'],answer['visible'],' / '.join(answer['options']),again['state']if again else ''])
    return counts,lines
def run(name,mode):
    data,near=read_scope(name)
    dest=private(FIELD/'review89'/(name+'-'+mode))
    require(not dest.exists(),'report-exists')
    rows=[['단계','구도','기록한 상태','가림','바꾼 위치','앱 판정','앱이 짚은 위치','비교한 수','후보 단계','동일 위치 재검사']]
    all_counts=Counter();by={}
    for key,ref,block,images in data:
        values=predict(key,ref,images,mode)
        counts,lines=report(key,block,values)
        by[key]=dict(counts);all_counts.update(counts);rows.extend(lines)
        print(key,'checked',counts['photos'],'slot/group',counts['slot_or_group'],'/',counts['changes'],flush=True)
    require(all_counts['photos']==6*len(SCOPE[name]) and all_counts['changes']==all_counts['alerts']+all_counts['change_hold']+all_counts['change_quiet'],'accounting')
    info=dict(code='fieldscore89',scope=name,mode=mode,version=88,apk=APK,model=sha(LOCK.read_bytes()),summary=dict(all_counts),stages=by,
        source='user-confirmed field88 intake only',near_pairs_for_human_review=near,independent_real_world_claim=False,masked_truth=False,
        external_transfer=False,automatic_approval=False,training=False,notice='Desktop build of the same native library. Album and center-square modes are different protocols. No pixel-mask labels. A matching group means one member only. Confirm in the installed APK.')
    dest.mkdir(parents=True,exist_ok=False)
    src.own(dest/'steps.csv',src.csv_bytes(rows));src.own(dest/'report.json',src.dump(info))
    print('complete',dict(all_counts),'near pairs',near,flush=True)
def example():
    """Existing illustrated controls only. No access to a field intake, no data appended to reports."""
    e=engine()
    table={r['stage']:r for r in json.loads(src.TABLE.read_bytes())['items']}
    with zipfile.ZipFile(src.locked(src.REL/'Practice-PNG.zip',src.REL))as z:
        for k in ('truck-14','truck-11','truck-40','truck-10','helicopter-10'):
            source=[]
            for suffix in ('1-normal','2-missing','3-repaired'):
                b=z.read('31146-'+k+'-'+suffix+'.png')
                with Image.open(io.BytesIO(b),formats=['PNG'])as im:source.append(picture(np.asarray(im.convert('RGB')),'album'))
            require(len(set(sha(im.tobytes())for im in source))==3,'repeated')
            results=[single(e,k.split('-')[0],image,k,table[k],search=(k=='truck-14'))for image in source[:2]]
            require([x['state']for x in results]==['QUIET','REVIEW']and results[1]['index']>=0,'exercise')
            follow=single(e,k.split('-')[0],source[2],k,table[k],results[1]['index'],False)
            require(follow['state']=='CLEARED'and follow['location']==results[1]['location'],'exercise-clear')
            print('Synthetic practice only',k,results[0]['state'],results[1]['state'],results[1]['location'],follow['state'],flush=True)
def main(args):
    if args==['exercise']:example();return
    require(len(args)==2 and args[0]in SCOPE and args[1]in ('album','center'),'use exercise OR first|extra|dev|hold album|center')
    run(*args)
if __name__=='__main__':
    try:main(sys.argv[1:])
    except Invalid as e:print('Stopped',str(e));sys.exit(2)
    except (OSError,ValueError,TypeError,KeyError,IndexError,UnicodeError,AssertionError):print('Stopped. Check project files, native engine and approved local intake.');sys.exit(3)
