"""Generate view bank and research metadata. Never fabricate manual page/step links."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from batch import setup
import raster
def views(c,g):
    c.triangles35=raster.peel
    values=[]
    for yaw,pitch in c.VIEWS40:
        r,t,f=c.camera40(g,yaw,pitch)
        px,contrast=c.evidence40(g,r,t,f,164)
        values.append((r,t,px,contrast))
    return dict(zip(('rotation','shift','visible','contrast'),map(np.stack,zip(*values))))
if __name__=='__main__':
    core,cad,folder=sys.argv[1:]
    c=setup(core)
    with np.load(cad) as data:g=c.NS(**dict(data))
    parts=json.loads(Path(cad).with_suffix('.parts.json').read_bytes())['parts']
    g.count=len(parts)
    out=Path(folder);out.mkdir(exist_ok=False)
    np.savez_compressed(out/'view-stage.npz',**views(c,g))
    design=[None]+[r['design'] for r in parts]
    info=dict(diameter=float(g.diameter),count=g.count,design=design,rows=parts,name='stage')
    (out/'config.partial.json').write_text(json.dumps(dict(stages={'stage':info}),indent=2))
    (out/'Bindings.draft.json').write_text(json.dumps(dict(verified=False,items=[dict(stage='stage',total=g.count,slots=g.added.tolist(),parts=[design[i] for i in g.added],ids=None,manual=None)]),indent=2))
    print('26 candidate views; manual links NOT established')
