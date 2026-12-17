"""Six new diagnostic pairs. Original bench layout, no OMR assembly or photographic background."""
from pathlib import Path
import json,sys,copy
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cad import Library,build
from historical import pair82
def make(library,folder):
    lib=Library(library)
    def brick(design,c,x,y,z):
        return dict(design=design+'.dat',color=c,center=[x,y,z],rot=[1,0,0,0,1,0,0,0,1])
    # Two courses of bricks and a contrasting 2x4 plate on top.
    parts=[brick('3001',color,x,0,z) for x,color in [(-40,1),(40,4)] for z in (-40,0,40)]
    parts+=[brick('3001',14,0,-24,z) for z in (-40,0,40)]
    parts.append(brick('3020',2,0,-32,0))
    row={'parts':parts,'added':[10]}
    g=build(lib,row);g.lib=lib;g.count=len(parts)
    g.design=[None]+[r['design'] for r in parts]
    folder.mkdir(exist_ok=False)
    for n,kind in enumerate(['missing','shift','rotate','replace','paint','covered']):
        after=copy.deepcopy(parts[-1])
        if kind=='shift':after['center'][2]+=20
        if kind=='rotate':after['rot']=[0,0,1,0,1,0,-1,0,0]
        if kind=='replace':after['design']='3022.dat'
        candidate={'slot':10}
        if kind in ('shift','rotate','replace'):candidate['after']=after
        for attempt in range(64):
            seed=99031+100*n+attempt
            pair=pair82(g,dict(part=parts),(kind,seed),{kind:[candidate]},set())
            if pair and pair[1]['before']>850 and pair[1]['camera_mode'] in ('front','large','angled') and (kind=='covered' or pair[1]['signal']>400):break
        else:raise ValueError(kind)
        raw,label=pair
        for name,image in zip(['normal','query'],raw['image']):
            Image.fromarray(image).save(folder/(kind+'-'+name+'.png'))
        meta=dict(kind=kind,query_label=int(kind!='covered'),seed=seed,role='illustration',source='original bench, LDraw library render')
        (folder/(kind+'.json')).write_text(json.dumps(meta,indent=2))
        print(kind,seed,flush=True)
if __name__=='__main__':make(sys.argv[1],Path(sys.argv[2]))
