"""V3.2 full dataset reader. Keep the verified ZIP intact, including its original file paths."""
import collections, hashlib, io, json, math, os, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

RUN = 'full_v32_312_gpu_pose'
ARCHIVE_SHA = 'a179331cb612c95156d53b90a1b8130158206a100975efa5c1d6621bcf90da2a'
MODEL = 'facebook/dinov3-vitb16-pretrain-lvd1689m'
REV = '5931719e67bbdb9737e363e781fb0c67687896bc'
TRAIN = {'31048', '31066', '31157', '31161'}
VAL = {'31153'}
LABELS = ('normal','missing','wrong_position','wrong_rotation')
def require(ok, msg):
    if not ok: raise ValueError(msg)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''): h.update(b)
    return h.hexdigest()
def atomic(path, save):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f: save(f)
    os.replace(tmp,path)
def write(p, data):
    atomic(p, lambda f:f.write(json.dumps(data,indent=2,allow_nan=False).encode()))

def partition(rows, binary=False):
    train=[]; val=[]; keys=('stage_id','state_id','view_id','sample_id')
    for i,r in enumerate(rows):
        require(r['product_id'] in TRAIN|VAL and r['stage_id']==f"{r['product_id']}/{r['assembly_id']}/step_{r['step']:03d}",'Unknown product or stage')
        (train if r['product_id'] in TRAIN else val).append(i)
        require(r['label'] in LABELS and r['condition_deg']==5 and
                any(abs(r['pair_angle_deg']-a)<1e-6 for a in (1.25,2.5,3.75,5.0)), 'Angle or label mismatch')
        if binary: require(r['binary_label']==('normal' if r['label']=='normal' else 'error'),'Binary label mismatch')
        elif r['label']!='normal': require(r['quality_status']=='usable_candidate','Ambiguous 4-class target')
    require(len(set(r['sample_id'] for r in rows))==len(set(r['query_dir'] for r in rows))==len(rows),'Repeated query')
    for k in keys:
        require(not {rows[i][k] for i in train}&{rows[i][k] for i in val},'Leakage: '+k)
    paths=lambda ix:{rows[i][k] for i in ix for k in ('reference_dir','query_dir')}
    require(not paths(train)&paths(val),'Image overlap')
    info={}
    for name,ix,ns,expected in [('train',train,237,4852 if binary else 4407),('validation',val,75,1246 if binary else 1107)]:
        counts=collections.Counter(rows[i]['binary_label' if binary else 'label'] for i in ix)
        stages=len({rows[i]['stage_id'] for i in ix})
        require(len(ix)==expected and stages==ns and len(counts)==(2 if binary else 4),'Unexpected split')
        info[name]=dict(products=sorted({rows[i]['product_id'] for i in ix}),stages=stages,samples=len(ix),
                        states=len({rows[i]['state_id'] for i in ix}),labels=dict(counts))
    return np.array(train),np.array(val),info

class Data:
    def __init__(self, path):
        print('Checking the 7.87 GiB ZIP SHA-256 ...',flush=True)
        require(sha(path)==ARCHIVE_SHA,'Wrong ZIP or incomplete upload')
        self.z=zipfile.ZipFile(path)
        names=self.z.namelist()
        require(len(names)==len(set(names))==87567 and sum(n.endswith('/rgb.png') for n in names)==9516,'ZIP inventory')
        report=self.json('reports/report.json')
        require(report['status']=='PASS' and report['manifest_complete'] and report['successful_stages']==312 and
                report['rendered_images']==9516 and report['geometry_exit_code']==0,'Invalid report')
        contract=self.json('run_contract.json')
        require(contract['angle_cap']==5 and contract['resolution']==512 and contract['views']==4,'Wrong camera contract')
        canonical=self.json('manifests/canonical_views.json')
        self.targets={x['stage_id']:x['target_instance_ids'] for x in canonical}
        self.four=self.json('manifests/judgement_samples.json')
        self.rows=self.json('manifests/binary_samples.json')
        self.tr4,self.va4,four=partition(self.four)
        self.tr2,self.va2,two=partition(self.rows,True)
        lookup={r['sample_id']:i for i,r in enumerate(self.rows)}
        self.indices=np.array([lookup[r['sample_id']] for r in self.four])
        for r,i in zip(self.four,self.indices):
            require(all(self.rows[i][k]==v for k,v in r.items()),'Binary and judgement samples differ')
        self.groups=collections.defaultdict(list)
        for i,r in enumerate(self.rows):
            self.groups[r['stage_id']].append(i)
            for k in ('query_dir','reference_dir'):
                self.z.getinfo(RUN+'/'+r[k]+'/rgb.png')
        require(len(self.groups)==312 and set(self.groups)==set(self.targets),'Stage list')
        require(len({r['reference_dir'] for r in self.rows})==1248,'Reference count')
        self.summary=dict(archive_sha256=ARCHIVE_SHA,four_class=four,binary=two,reserved_test=['21005','31039'],
                          model=MODEL,revision=REV,views_degrees=[1.25,2.5,3.75,5],reference_images=1248,
                          partial_coverage_stages=report['canonical_partial_coverage_stages'])
    def read(self,path):
        return self.z.read(RUN+'/'+path)
    def json(self,path):return json.loads(self.read(path))
    def image(self,path,mask=False):
        with Image.open(io.BytesIO(self.read(path))) as im:
            require(im.size==(512,512),'Wrong resolution '+path)
            return np.array(im if mask else im.convert('RGB'))
    def roi(self,r):
        path=r['reference_dir']
        a=self.json(path+'/annotation.json')
        require(a['variant']=='reference' and a['stage_id']==r['stage_id'],'Wrong reference')
        by_id={p['instance_id']:p['mask_id'] for p in a['parts']}
        ids=[by_id[u] for u in self.targets[r['stage_id']]]
        region=np.isin(self.image(path+'/instance_mask.png',True),ids)
        grid=region.reshape(32,16,32,16).any((1,3))
        if not grid.any():return np.ones(1024,dtype=bool),True
        pad=np.pad(grid,2)
        return np.logical_or.reduce([pad[i:i+32,j:j+32] for i in range(5) for j in range(5)]).ravel(),False
    def inspect(self):
        checked=set(); empty=0
        for r in self.rows:
            ref=r['reference_dir']
            if ref not in checked:
                checked.add(ref)
                self.image(ref+'/rgb.png')
                empty+=int(self.roi(r)[1])
            self.image(r['query_dir']+'/rgb.png')
        print('Decoded',len(checked)+len(self.rows),'unique RGB images, empty reference ROIs:',empty)

if __name__=='__main__':
    import sys
    dataset=Data(Path(sys.argv[1]))
    print(json.dumps(dataset.summary,indent=2))
    if '--decode' in sys.argv:dataset.inspect()
