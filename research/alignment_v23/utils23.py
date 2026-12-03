from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'alignment_v22'))
from utils22 import *
V22=Path(__file__).resolve().parent.parent/'alignment_v22'
ROOT=Path(__file__).resolve().parent
for folder in ['source','results','cache','previews']:(ROOT/folder).mkdir(exist_ok=True)

def refs_for(seq,external=False):
 records=read(V20/('source/templates-external.json' if external else 'source/templates-development.json'))['records']
 if seq in records:return [{**t,'path':str((V20/t['path']).resolve())} for t in records[seq]['templates']]
 records=read(R/'alignment_v19/source/templates-external.json')['records']
 return [{**t,'path':str((R/'alignment_v19'/t['path']).resolve())} for t in records[seq]['templates']]
