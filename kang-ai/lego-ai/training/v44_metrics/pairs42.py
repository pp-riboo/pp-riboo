"""Binary paired RGB adapter for raw local files or the standalone server ZIP.
The official splits come from the frozen OMR plan. This module does not train.
"""
import json,io,zipfile
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
import numpy as np
from PIL import Image

BASE='full_v32_312_gpu_pose'
NEW='omr42_main'
KEYS=('reference_dir','query_dir')

def require(ok,msg):
    if not ok:raise ValueError(msg)

def read(p):return json.loads(Path(p).read_bytes())

class Pairs:
    @classmethod
    def local(cls,repo,partial=None):
        repo=Path(repo)
        root=repo/'dataset/v3_render'
        plan=read(repo/'results'/NEW/'plan.json')
        if partial is None:
            summary=read(root/NEW/'combined/summary.json')
            require(summary['manifest_complete'] and summary['additional_plan']==plan['plan_sha256'],'Incomplete generation')
            rows=read(root/NEW/'combined/binary_samples.json')
        else:
            rows=read(root/'sub4/combined/binary_samples.json')+list(partial)
        return cls(rows,plan['split'],root=root,preview=partial is not None)
    @classmethod
    def archives(cls,folder):
        folder=Path(folder)
        extra=folder/'lego_v42_all.zip'
        with zipfile.ZipFile(extra) as z:
            meta=json.loads(z.read('summary.json'))
            require(meta['manifest_complete'],'Incomplete archive')
            rows=json.loads(z.read('binary.json'))
        return cls(rows,meta['products'],files={BASE:extra,'sub4':extra,NEW:extra})
    def __init__(self,rows,split,root=None,files=None,preview=False):
        self.rows=[dict(x) for x in rows]
        self.root=root
        self.files=files
        self._z={}
        self.preview=preview
        self.train=[];self.val=[];self.norm={};self.pool=defaultdict(list)
        train=set(split['train']);val=set(split['validation'])
        reserved=set(split['test_reserved_not_generated'])
        require(not train&val and not (train|val)&reserved and val=={'31153'},'Product leakage')
        seen=set()
        for i,r in enumerate(self.rows):
            p=r['product_id'];stage=r['stage_id'];group=r['dataset_root']
            require(group in (BASE,'sub4',NEW) and p in train|val,'Unknown source')
            require(stage.startswith(p+'/') and r['sample_id'].startswith(stage+'/'),'Stage mismatch')
            require(r['sample_id'] not in seen,'Duplicate pair')
            seen.add(r['sample_id'])
            require(0<r['pair_angle_deg']<=5.00001 and r['condition_deg']==5,'Wrong view')
            require(r['binary_label']==('normal' if r['label']=='normal' else 'error'),'Label mismatch')
            for k in KEYS:
                path=PurePosixPath(r[k])
                require(path.parts[:4]==('products',*stage.split('/')) and '..' not in path.parts,'Wrong image path')
                r[k]=group+'/'+path.as_posix()
            r['stage']=stage
            r['angle']=round(r['pair_angle_deg'],2)
            if r['label']=='normal':
                require(r['reference_dir'] not in self.norm,'Duplicate reference')
                self.norm[r['reference_dir']]=i
            elif p in train:
                self.pool[stage].append(i)
            (self.train if p in train else self.val).append(i)
        require(all(r['reference_dir'] in self.norm and self.rows[self.norm[r['reference_dir']]]['view_id']==r['view_id'] for r in self.rows),'Unpaired image')
        if not preview:
            require({r['product_id'] for r in self.rows}==train|val,'Missing product')
            require(len({r['stage'] for r in self.rows})==1212,'Missing stage')
    def __len__(self):return len(self.rows)
    def image(self,name):
        if self.root is None:
            path=self.files[name.split('/')[0]]
            if path not in self._z:self._z[path]=zipfile.ZipFile(path)
            src=io.BytesIO(self._z[path].read(name))
        else:src=self.root/name
        with Image.open(src) as im:
            require(im.size==(512,512),'Unexpected resolution')
            return np.array(im.convert('RGB'))
    def __getitem__(self,i):
        r=self.rows[i]
        return dict(id=r['sample_id'],rgb=np.stack([self.image(r[k]+'/rgb.png') for k in KEYS]),y=int(r['binary_label']=='error'))
    def close(self):
        for f in self._z.values():f.close()
        self._z.clear()
    def __getstate__(self):return dict(self.__dict__,_z={})
