"""Paired RGB inputs. Query annotations are read only as supervised targets."""
from functools import lru_cache
import numpy as np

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
    return known

class Pairs(Dataset):
    def __init__(self,path,data,indices,known):
        self.path=path
        self.items=[(data.rows[i],int(i) in known) for i in indices]
        # Reuse the verified archive for the entire run. Never reopen it in workers.
        self.data=data
        self.reference=lru_cache(maxsize=256)(self.data.image)
        self.masks=lru_cache(maxsize=len(self.items))(self._masks)
    def __len__(self):return len(self.items)
    def _masks(self,i):
        row,known=self.items[i]
        error=row['label']!='normal'
        masks=np.zeros((3,32,32),dtype=np.float32)
        if known and error:
            expected,actual,union=[self.data.image(row[k+'_mask_path'],True)>0 for k in ['expected','actual','correction']]
            require(union.any() and np.array_equal(expected|actual,union),'Mask union mismatch '+row['sample_id'])
            if row['label']=='missing':require(not actual.any(),'Missing part has actual pixels')
            # Preserve small parts intersecting even a single 16x16 patch.
            masks=np.stack([union,expected,actual]).reshape(3,32,16,32,16).any((2,4)).astype('f')
        return masks
    def __getitem__(self,i):
        row,known=self.items[i]
        pair=np.stack([self.reference(row['reference_dir']+'/rgb.png'),
                       self.data.image(row['query_dir']+'/rgb.png')])
        error=row['label']!='normal'
        return dict(rgb=pair,mask=self.masks(i),y=LABELS.index(row['label']) if known else -100,
                    error=int(error),id=row['sample_id'],angle=round(row['pair_angle_deg'],2))
