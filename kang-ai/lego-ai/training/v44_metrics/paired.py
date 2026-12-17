"""Train-only mask attachment, keyed by immutable row IDs in the portable archive."""
from archive import HERE,require,sha
import hashlib
import numpy as np
MASKS=HERE.parent/'v44_binary'/'targets.npz' # reuse the unchanged, checksum-verified V4.4 targets
SHA='e232ac3b9e4101873edb1b8a27cab0d005f41111e04c48fa43f20a27b148a3c7'

def load_targets(d):
    require(sha(MASKS)==SHA,'Patch target checksum mismatch')
    ids=[i for i in d.train if d.rows[i]['binary_label']=='error']
    expected=hashlib.sha256('\n'.join(d.rows[i]['sample_id'] for i in ids).encode()).hexdigest()
    with np.load(MASKS,allow_pickle=False) as f:
        require(str(f['manifest'])==d.manifest and f['ids'].tolist()==ids and
                expected==str(f['names_sha']),'Patch targets do not match training IDs')
        c=f['counts']
    require(c.shape==(len(ids),32,32) and c.max()<=256 and c.sum((1,2)).min()>0,'Invalid correction masks')
    return {i:m for i,m in zip(ids,c)}

def triplet_indices(rows,ids):
    # Pairs are shuffled inside each rank. Never assume adjacency or a fixed class order.
    mates={}
    for j,i in enumerate(ids):
        row=rows[i]
        label=row['binary_label']
        pair=mates.setdefault(row['reference_dir'],{})
        require(label not in pair,'Repeated pair')
        pair[label]=j
    indices=[]
    for pair in mates.values():
        require(set(pair)=={'normal','error'},'Unmatched reference')
        a,b=pair['normal'],pair['error']
        require(rows[ids[a]]['view_id']==rows[ids[b]]['view_id'],'Mismatched view')
        indices.append((a,b))
    return indices

def verify_schedule(d,plans,targets):
    for plan in plans:
        for j in range(0,len(plan),16):
            for rank in (0,1):
                ids=plan[j+rank:j+16:2]
                matched=triplet_indices(d.rows,ids)
                require(len(matched)==4 and all(ids[b] in targets for _,b in matched),'Missing triplet or target')

