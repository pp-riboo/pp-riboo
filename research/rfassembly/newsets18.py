"""Registration of fresh OMR assemblies for a paired normal/omission challenge. Real-image scores remain separate."""
from plan18 import *
from bank12 import *
from steps13 import family13,BOOK13
from scopecam11 import raw_views11,unit_mesh,handed11,card,intervention
from pictures15 import plate15
NEVER18=S18/'novel.json'
BUILT18=S18/'render'
SCENES18=['narrow','tilted','narrow_partial','tilted_partial','narrow','tilted','narrow_partial','tilted_partial','narrow','tilted','tiny','hidden']
def newunits18():
    roles,used=family13()
    products=set(roles)
    shapes=set(used)
    for rows in read09(BOOK13)['data'].values():
        for rec in rows:
            products.add(rec['code']);shapes.update(rec['hashes'])
    return products,shapes
def base18():
    return dict(catalog=sha09(CAT),roles=sha09(BOOK13),program=sha09(A/'newsets18.py'),study=sha09(A/'protocol18.json'),
          exclusions='OMR products and normalized shape signatures used in the v10 to v13 selected cohorts, plus reserved holdouts. The public catalog itself has been indexed before. No claim about industrial pretraining history.',
          plan='48 other products. Twelve paired renders each, including a tilted handset, partial views, small targets and fully hidden controls. Slots from current and earlier OMR steps. Same synthetic camera in each pair. Predict on shuffled individual images without labels. Grade after sealing all predicts. Reuse the frozen v12 error cutoffs.',
          criteria='All source pairs included in image counts and normal false alerts. A visible omission needs at least 16 visible target pixels and at least 8 changed target pixels of absolute RGB difference over 3. Require a reported slot and pixel within the visible target. Same ID at a different place is an error. Fully hidden or identical views cannot certify a physical assembly. Do not turn a drop in false alerts into an automatic approval.',
          settings=SCENES18,seed=SEED18+448)
def choose_units18():
    assert not LOCK18.exists()
    products,shapes=newunits18()
    q=defaultdict(list)
    for r in read09(CAT)['records']:
        code=r['set'].split('-')[0]
        if code in products or not 6<=len(r['part'])<=32 or r['add'][0]<=1:continue
        q[code].append(r)
    rng=np.random.default_rng(SEED18+448);codes=sorted(q);rng.shuffle(codes)
    cases=[]
    for c in codes:
        options=q[c];rng.shuffle(options)
        options.sort(key=lambda r:abs(len(r['part'])-(7+(len(cases)*9)%26)))
        for item in options[:22]:
            f=canonical_poses(item['part'])
            if f in shapes:continue
            try:ok=connected_boxes(item['part'])
            except (KeyError,UnicodeError,ValueError,RecursionError):continue
            if not ok:continue
            shapes.add(f);cases.append(dict(**item,geometry=f));break
        if len(cases)==48:break
    assert len(cases)==48
    frozen_file(NEVER18,dict(config=base18(),rows=cases))
@lru_cache(1)
def novel18():
    v=read09(NEVER18);assert v['config']==base18()
    products,shapes=newunits18()
    for r in v['rows']:
        code=r['set'].split('-')[0]
        assert code not in products and canonical_poses(r['part'])==r['geometry']and r['geometry']not in shapes
        products.add(code);shapes.add(r['geometry'])
    return v['rows']
def synth18(row,i):
    shape=handed11(mesh_of(row['part'],row['geometry']))
    mesh=unit_mesh(shape)
    fields=[];pictures=[];truth=[];added=row['add'];previous=[x for x in range(1,len(row['part'])+1)if x not in added]
    for j,mode in enumerate(SCENES18):
        seed=SEED18+104941+1037*i+31*j;rng=np.random.default_rng(seed)
        slot=int(rng.choice(added if (j//2+i)%2 else previous))
        intact,removed,palette,_=raw_views11(rng,row['part'],mesh,[slot],'missing')
        mask=(intact[:,:,0]==slot).astype('u1')
        base=plate15(rng,False)if i%4==1 else np.float32(rng.uniform(36,213,(1,1,3))+cv2.resize(rng.normal(0,13,(8,9,3)).astype('f'),(384,384)))
        tint=rng.uniform(.77,1.20,3).astype('f')
        noise=rng.normal(0,rng.uniform(1.,6.),(384,384,3)).astype('f')
        pics=[card(b,palette,noise,base,tint)for b in (intact,removed)]
        rotation=0.;zoom=1.
        if mode.startswith('tilted')or mode=='tiny':
            rotation=float(rng.choice([-1,1])*rng.uniform(52,163))if mode!='tiny'else 0.
            zoom=float(rng.uniform(.77,.91)if mode!='tiny'else rng.uniform(.17,.32))
            mat=cv2.getRotationMatrix2D((191.5,191.5),rotation,zoom)
            mat[:,2]+=rng.uniform(-73,73,2)if mode=='tiny'else rng.uniform(-14,14,2)
            support=cv2.warpAffine(np.ones_like(mask),mat,(384,384),flags=cv2.INTER_NEAREST)>0
            def place(v):
                z=cv2.warpAffine(v,mat,(384,384))
                return np.where(support[:,:,None],z,np.uint8(base.clip(0,255)))
            pics=[place(v)for v in pics]
            mask=cv2.warpAffine(mask,mat,(384,384),flags=cv2.INTER_NEAREST)
        if ('partial'in mode or mode=='hidden')and mask.any():
            pics,mask,cover,_=intervention(pics,mask,'hidden'if mode=='hidden'else'partial',seed+50687)
        gap=np.max(np.abs(pics[0].astype('i')-pics[1]),2)
        area=int(mask.sum());different=int(((mask>0)&(gap>3)).sum())
        visible=area>=16 and different>=8 and mode!='hidden'
        fields.append(dict(scene=mode,target=slot,design=row['part'][slot-1]['design'],latest=slot in added,roll=rotation,scale=zoom,
            comparable=visible,area=area,signal=different,identical=not bool(gap.any())))
        truth.append(np.packbits(mask>0,axis=1))
        pictures.extend(pics)
    idx=np.random.default_rng(SEED18+917*i+8462).permutation(len(pictures))
    return np.stack(pictures)[idx],np.argsort(idx),np.stack(truth),fields
def novelpath18(i):
    assert 0<=i<48
    return BUILT18/f'unit-{i:02}'
def generate18():
    assert LOCK18.exists()and not INFER18.exists()
    cv2.setNumThreads(1);BUILT18.mkdir(exist_ok=True)
    index=[]
    for i,row in enumerate(novel18()):
        base=novelpath18(i);a=base.with_suffix('.npy');b=base.with_suffix('.npz');c=base.with_suffix('.json')
        if not c.is_file():
            image,order,masks,meta=synth18(row,i)
            if not a.exists():
                with a.open('xb')as f:np.save(f,image)
            else:assert np.array_equal(np.load(a,allow_pickle=False),image)
            if not b.exists():
                with b.open('xb')as f:np.savez(f,order=order,masks=masks,meta=json.dumps(meta))
            else:
                with np.load(b,allow_pickle=False)as v:assert np.array_equal(v['order'],order)and np.array_equal(v['masks'],masks)
            frozen_file(c,dict(freeze=sha09(LOCK18),rgb=sha09(a),labels=sha09(b)))
        v=read09(c)
        assert v==dict(freeze=sha09(LOCK18),rgb=sha09(a),labels=sha09(b))
        index.append(sha09(c))
        if (i+1)%12==0:print('new OMR paired product',i+1,flush=True)
    frozen_file(BUILT18/'ledger.json',dict(fixed=sha09(NEVER18),checks=index))
def rgb18(i):
    p=novelpath18(i)
    z=read09(BUILT18/'ledger.json')
    assert z['fixed']==sha09(NEVER18)and z['checks'][i]==sha09(p.with_suffix('.json'))
    assert sha09(p.with_suffix('.npy'))==read09(p.with_suffix('.json'))['rgb']
    return np.load(p.with_suffix('.npy'),allow_pickle=False)
if __name__=='__main__':
    if '--choose'in sys.argv:choose_units18()
    if '--build'in sys.argv:generate18()
    print('registered OMR',len(novel18()),'parts',len(set(p['design']for r in novel18()for p in r['part'])))
