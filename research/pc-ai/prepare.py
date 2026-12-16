"""Materialize only the allowed train/dev records locally from the pinned upstream JSONL."""
import sys,json,hashlib,argparse
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from cad import parse
SOURCE='02ba2d479cb2b590515111585ef5da3e12bcbc404449167a5d52cdcd0873a457'
def read(key):return json.loads((BASE/'manifest'/key).read_bytes())
def materialize(path):
    rows=read('products.json')
    lookup={r['source_index']:r for r in rows}
    edits=read('edits.json')
    if len(lookup)!=424 or len(set(r['family'] for r in rows))!=424:raise ValueError('split collision')
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SOURCE:raise ValueError('wrong JSONL version')
    with path.open(encoding='utf8') as f:
        for i,line in enumerate(f):
            if i not in lookup:continue
            o=json.loads(line);r=lookup[i]
            if r['omr']!=o['set_num']:raise ValueError('source mismatch')
            r.update(parse(o['mpd_content'],r['block'],r['stage']))
            if len(r['parts'])!=r['n']:raise ValueError('wrong stage')
            if r['id']=='train/0236':
                # Nested transforms in the original importer had two rounding ties.
                for p in r['parts']:
                    if p['design']=='4070.dat' and p['center']==[-8.5823,-48.,157.6745]:p['center'][0]=-8.5822
                    if p['design']=='4070.dat' and p['center']==[65.3281,-48.,127.0598]:p['center'][0]=65.3282
            for options in edits[r['id']].values():
                for opt in options:
                    before=r['parts'][opt['slot']-1]
                    change={k:opt.pop(k,before[k]) for k in ['color','design']}
                    for k in ('center','rot'):
                        change[k]=(np.array(before[k])+opt.pop(k+'_delta')).round(6).tolist()
                    opt['after']=change
    if not all('parts' in r for r in rows):raise ValueError('incomplete source')
    cache=BASE/'.local'
    cache.mkdir(exist_ok=True)
    for name,data in [('products',rows),('moves',edits)]:
        p=cache/(name+'.json')
        temp=p.with_suffix('.part')
        temp.write_text(json.dumps(data),encoding='utf8')
        temp.replace(p)
    print('Local CAD index ready: 387 train + 37 dev')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('jsonl',type=Path)
    materialize(p.parse_args().jsonl)
