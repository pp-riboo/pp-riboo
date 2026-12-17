"""Paired RGB inputs. Query annotations are read only as supervised targets."""
import os,zipfile,io
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from archive import LABELS,RUN,require

def validate(data):
    byid={p['pair_id']:p for p in data.json('manifests/pairs.json')}
    require(len(byid)==7020,'Pair count changed')
    known=set(data.indices.tolist())
    for i,r in enumerate(data.rows):
        view=r['view_id'].split('/')[-1]
        stage=r['stage_id']
        require(r['reference_dir']==f'products/{stage}/normal/reference/{view}','Wrong reference')
        if r['label']=='normal':
            require(i in known and r['query_dir']==f'products/{stage}/normal/normal_query/{view}','Wrong normal')
            continue
        p=byid[r['sample_id']]
        require(p['binary_error_candidate'] and p['four_class_eligible']==(i in known)
                and p['error_type']==r['label'] and p['reference_dir']==r['reference_dir']
                and p['error_query_dir']==r['query_dir'],'Pair identity')
        require((r['quality_status']=='usable_candidate' if i in known else r['quality_status']=='partial_evidence'),'Quality mismatch')
        for k in ('expected','actual','correction'):
            key=k+'_mask_path'
            require(r[key]==p[key],'Mask path mismatch')
            data.z.getinfo(RUN+'/'+r[key])
    data.z.close()
    return known

class Pairs(Dataset):
    def __init__(self,path,data,indices,known):
        self.path=path
        self.items=[(data.rows[i],int(i) in known) for i in indices]
        self.z=None
        self.pid=None
    def __len__(self):return len(self.items)
    def __getstate__(self):
        return dict(self.__dict__,z=None,pid=None)
    def img(self,name,mask=False):
        if self.pid!=os.getpid():
            self.z=zipfile.ZipFile(self.path)
            self.pid=os.getpid()
        with Image.open(io.BytesIO(self.z.read(RUN+'/'+name))) as im:
            require(im.size==(512,512),name)
            return np.array(im)>0 if mask else np.array(im.convert('RGB'))
    def __getitem__(self,i):
        row,known=self.items[i]
        pair=np.stack([self.img(row[k]+'/rgb.png') for k in ['reference_dir','query_dir']])
        error=row['label']!='normal'
        masks=np.zeros((3,32,32),dtype=np.float32)
        if known and error:
            expected,actual,union=[self.img(row[k+'_mask_path'],True) for k in ['expected','actual','correction']]
            require(union.any() and np.array_equal(expected|actual,union),'Mask union mismatch '+row['sample_id'])
            if row['label']=='missing':require(not actual.any(),'Missing part has actual pixels')
            # Preserve small parts intersecting even a single 16x16 patch.
            masks=np.stack([union,expected,actual]).reshape(3,32,16,32,16).any((2,4)).astype('f')
        return dict(rgb=pair,mask=masks,y=LABELS.index(row['label']) if known else -100,
                    error=int(error),id=row['sample_id'],angle=round(row['pair_angle_deg'],2))
