"""Pinned replay of the family allocation or independent candidate scan on a new MPD."""
import sys,argparse,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cad import parse
def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--mpd',type=Path)
    p.add_argument('--family')
    a=p.parse_args()
    rows=json.loads((Path(__file__).parent/'manifest/products.json').read_bytes())
    if a.mpd:
        if not a.family or not a.family.isdigit():raise ValueError('numeric product family required')
        if a.family in {str(r['family']) for r in rows}:raise ValueError('family already reserved')
        text=a.mpd.read_text(encoding='utf-8-sig')
        if not ('!LICENSE Redistributable under CCAL version 2.0' in text or '!LICENSE Licensed under CC BY 4.0' in text):raise ValueError('review license first')
        options=[]
        chunks=text.split('0 FILE ')[1:] or [text]
        for block,s in enumerate(chunks):
            for stage in range(1,min(500,2+s.count('0 STEP')+s.count('0 ROTSTEP'))):
                try:r=parse(text,block,stage)
                except (ValueError,IndexError):continue
                n=len(r['parts'])
                if 12<=n<=120:
                    cost=min(abs(n-k) for k in [21,46,74,97,122])
                    options.append((cost,block,stage,n))
        if not options:raise ValueError('no stage in range')
        cost,block,stage,n=min(options)
        result=dict(family=a.family,block=block,stage=stage,n=n,role='unassigned',requires_review=True)
    else:
        assert len({q['family'] for q in rows})==len(rows)==424
        result=[{k:r[k] for k in ['family','id','omr','stage','block','source_index','assembly']} for r in rows]
    with a.out.open('x',encoding='utf8') as f:json.dump(result,f,indent=1)
if __name__=='__main__':main()
