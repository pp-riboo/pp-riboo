"""Local preparation of public real views. Each reference is an intact view of that assembly."""
from frames04 import *
from PIL import Image
import re
W=P/'v05'
W.mkdir(exist_ok=True)
def compact(p):
    with Image.open(p) as im:
        im.draft('RGB',(512,512))
        assert im.width==im.height
        return np.asarray(im.convert('RGB').resize((384,384),Image.Resampling.LANCZOS))
def build():
    primary=read(R/'assembly_real_v57/manifest.json')
    known={x['image']:x['sha256'] for x in primary}
    records=[];ids={};hashes=set()
    def get(rel,cat):
        if rel not in ids:
            path=(R.parent/rel).resolve()
            assert path.is_relative_to(R) and '/MAD-Real/'+cat+'/' in rel
            digest=sha(path)
            assert digest not in hashes and known.get(rel,digest)==digest
            hashes.add(digest)
            tag=len(ids);ids[rel]=tag
            rgb=compact(path)
            assert cv2.imwrite(str(W/'frames'/f'{tag}.png'),rgb[:,:,::-1])
        return ids[rel]
    (W/'frames').mkdir(exist_ok=True)
    for row in primary:
        cat=row['category']
        assert cat in {'train':['Bird','Scorpion','Parrot'],'dev':['Unicorn'],'test':['Pig','Elephant']}[row['split']]
        i=get(row['image'],cat)
        refs=[get(s,cat) for s in row['references']]
        assert i not in refs and all('/train/good/' in s for s in row['references'])
        if row['label']:
            p=(R.parent/row['mask']).resolve()
            assert p.is_relative_to(R) and '/ground_truth/Missing/' in row['mask']
            mask=cv2.imread(str(p),0)
            mask=cv2.resize(mask,(384,384),interpolation=cv2.INTER_AREA)
            assert mask.max()>0 and cv2.imwrite(str(W/'frames'/f'{i}-gt.png'),mask)
        records.append(dict(index=i,refs=refs,split=row['split'],category=cat,label=row['label']))
    save(W/'mad.json',dict(records=records,total=len(ids)))
    print(len(ids),Counter((q['split'],q['label']) for q in records))
if __name__=='__main__':build()
