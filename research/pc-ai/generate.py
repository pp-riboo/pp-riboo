"""Rebuild nominated pairs locally. Always respect the product split."""
import argparse,json,sys
from pathlib import Path
from PIL import Image
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from cad import selected,build,Library
from historical import pair82,cv2
def main():
    p=argparse.ArgumentParser()
    p.add_argument('library');p.add_argument('out',type=Path)
    p.add_argument('--id',default='train/0000')
    p.add_argument('--seed-offset',type=int,default=0)

    a=p.parse_args()
    cv2.setNumThreads(1)
    lib=Library(a.library)
    actions=json.loads((HERE/'.local/moves.json').read_bytes())
    role=a.id.split('/')[0]
    if role not in ('train','dev'):raise ValueError('split')
    if role!='train' and a.seed_offset:raise ValueError('do not augment evaluation')
    labels=json.loads((HERE/f'manifest/{role}.json').read_bytes())
    a.out.mkdir(parents=True,exist_ok=False)
    rows={}
    for item in labels:
        if a.id==item['id'] or a.id==role:rows.setdefault(item['id'],[]).append(item)
    if not rows:raise ValueError('unknown product id')
    report=[]
    for key,group in rows.items():
        row=selected(key)
        g=build(lib,row);g.lib=lib;g.count=len(row['parts'])
        g.design=[None]+[r['design'] for r in row['parts']]
        safe={r['slot'] for r in group if r['supported']}
        for item in group:
            kind=item['kind'];seed=item['seed']+a.seed_offset
            pair=pair82(g,dict(part=row['parts']),(kind,seed),actions[key],safe)
            name=key.replace('/','-')+'-%03d'%item['pair']
            record=dict(id=name,kind=kind,seed=seed,generated=pair is not None)
            report.append(record)
            if pair is None:continue
            raw,label=pair
            dest=a.out/name;dest.mkdir()
            x,y=raw.pop('image')
            for k,img in [('normal',x),('query',y),('repaired',x)]:Image.fromarray(img).save(dest/(k+'.png'))
            np.savez_compressed(dest/'masks.npz',**raw)
            record['same_target']=label['slot']==item['slot']
            label.update(query_label=int(kind!='covered'),repaired='copy_of_normal',source=key)
            (dest/'label.json').write_text(json.dumps(label,indent=1))
    (a.out/'report.json').write_text(json.dumps(report,indent=1))
    print('rendered',sum(r['generated'] for r in report),'/',len(report))
if __name__=='__main__':main()
