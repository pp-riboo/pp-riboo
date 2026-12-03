"""New disjoint object selection before acquisition; public anonymous download."""
from pathlib import Path
import json,hashlib,sys
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'alignment_v19'
def main():
 d=json.loads((OLD/'source/mobilebrick-index.json').read_text());old=json.loads((OLD/'source/selection.json').read_text())['sequences'];index={r['name']:r for r in d['rows']};groups={}
 for name in index:
  if name.startswith('train/') and '/image/' in name and name.endswith('.jpg'):
   seq='/'.join(name.split('/')[:2])
   if seq not in old:groups.setdefault(seq,[]).append(name)
 sequences=sorted(groups,key=lambda s:hashlib.sha256(('v20/'+s).encode()).hexdigest());assert len(sequences)==85;split={s:('train' if i<60 else 'dev' if i<70 else 'external') for i,s in enumerate(sequences)};selected=[]
 for seq,role in split.items():
  images=sorted(groups[seq]);count=24 if role=='train' else 20;ids=[round(i*(len(images)-1)/(count-1)) for i in range(count)];assert len(set(ids))==count
  for i in ids:
   stem=Path(images[i]).stem
   for name in [images[i],seq+'/mask/'+stem+'.png',seq+'/pose/'+stem+'.txt',seq+'/intrinsic/'+stem+'.txt']:selected.append({**index[name],'split':role,'sequence':seq})
  selected.append({**index[seq+'/mesh/gt_mesh.ply'],'split':role,'sequence':seq})
 selection={'sequences':split,'files':selected,'protocol_sha256':hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),'source_index_sha256':hashlib.sha256((OLD/'source/mobilebrick-index.json').read_bytes()).hexdigest(),'v19_sequence_overlap':0}
 path=ROOT/'source/selection.json'
 if path.exists():assert json.loads(path.read_text())==selection
 else:path.write_text(json.dumps(selection,indent=2))
 # Reuse the CRC/SHA-verified range downloader with a fixed local selection.
 source=(OLD/'acquire.py').read_text();start=source.index(' missing=[]');end=source.index("\nif __name__")
 body=source[start:end].replace('max_workers=12','max_workers=24').replace('128*1024','8*1024*1024').replace('16*1024*1024','32*1024*1024');prefix=source[:source.index('def main():')]
 code=prefix+'\ndef download():\n d='+repr(d['url'])+'\n'
 # The downloader needs only URL/size and preselected rows; never recomputes splits.
 namespace={'__file__':str(ROOT/'acquire20.py')};exec(compile(prefix,str(ROOT/'acquire20.py'),'exec'),namespace);namespace.update(ROOT=ROOT)
 function='def download(d,selected,selection_path):\n records=[]\n'+body+'\ndownload(d,selected,selection_path)'
 namespace.update(d=d,selected=selected,selection_path=path);exec(compile(function,str(ROOT/'acquire20.py'),'exec'),namespace)
if __name__=='__main__':
 try:main()
 except Exception as e:print('Acquisition failed:',type(e).__name__,getattr(e,'code',''),flush=True);raise SystemExit(1)
