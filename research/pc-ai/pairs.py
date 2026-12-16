"""Iterate procedurally regenerated pairs. Never pass labels or ground-truth pose into the predictor."""
from pathlib import Path
import json,sys
from PIL import Image
import numpy as np
def pairs(folder):
    root=Path(folder)
    for item in json.loads((root/'report.json').read_bytes()):
        if not item['generated']:continue
        d=root/item['id']
        if not d.resolve().is_relative_to(root.resolve()):raise ValueError('bad sample ID')
        label=json.loads((d/'label.json').read_bytes())
        images=[]
        for name in ('normal','query'):
            with Image.open(d/(name+'.png')) as im:images.append(np.array(im.convert('RGB')))
        with np.load(d/'masks.npz',allow_pickle=False) as data:maps=dict(data)
        if int(np.unpackbits(maps['delta'],axis=-1).sum())!=label['signal']:raise ValueError('mask mismatch')
        if label['query_label']!=int(label['kind']!='covered'):raise ValueError('label mismatch')
        yield images[0],images[1],label['query_label'],label,maps
if __name__=='__main__':
    total=pos=0
    for x,y,k,r,m in pairs(sys.argv[1]):
        total+=1;pos+=k
    print('pairs',total,'changed',pos,'covered',total-pos)
