from utils22 import *
import urllib.request,zipfile,io
def fetch(url,path):
 path.parent.mkdir(parents=True,exist_ok=True)
 if not path.exists():
  part=path.with_suffix(path.suffix+'.part')
  with urllib.request.urlopen(url,timeout=60) as r,part.open('wb') as f:
   while b:=r.read(1024*1024):f.write(b)
  part.replace(path)
 return {'url':url,'path':path.relative_to(ROOT).as_posix(),'bytes':path.stat().st_size,'sha256':sha(path)}
def main():
 d=read(R/'alignment_v19/source/mobilebrick-index.json');idx={r['name']:r for r in d['rows']};old=read(V20/'development-records.json');roles={r['sequence']:r['split'] for r in old};used={r['sequence']+'/image/'+Path(r['path']).name for r in old};selected=[]
 for seq,role in sorted(roles.items()):
  available=sorted([n for n in idx if n.startswith(seq+'/image/') and n.endswith('.jpg') and n not in used],key=lambda n:hashlib.sha256(('v22/'+n).encode()).hexdigest());count=8 if role=='train' else 4
  for photo in available[:count]:
   stem=Path(photo).stem
   for name in [photo,seq+'/mask/'+stem+'.png',seq+'/pose/'+stem+'.txt',seq+'/intrinsic/'+stem+'.txt']:selected.append({**idx[name],'sequence':seq,'split':role})
 p=ROOT/'source/selection.json';obj={'files':selected,'sequences':roles,'protocol_sha256':sha(ROOT/'protocol.json')}
 if p.exists():assert read(p)==obj
 else:dump(p,obj)
 source=(R/'alignment_v19/acquire.py').read_text(encoding='utf-8');prefix=source[:source.index('def main():')];body=source[source.index(' missing=[]'):source.index('\nif __name__')].replace('max_workers=12','max_workers=16').replace('128*1024','4*1024*1024');ns={'__file__':str(ROOT/'acquire22.py')};exec(compile(prefix,str(ROOT/'acquire22.py'),'exec'),ns);ns.update(ROOT=ROOT,d=d,selected=selected,selection_path=p);exec(compile('def download():\n records=[]\n'+body+'\ndownload()',str(ROOT/'acquire22.py'),'exec'),ns)
 source_url='https://codeload.github.com/facebookresearch/segment-anything/zip/refs/heads/main';meta=[fetch(source_url,ROOT/'cache/sam-source.zip'),fetch('https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth',ROOT/'weights/sam_vit_b_01ec64.pth')]
 with zipfile.ZipFile(ROOT/'cache/sam-source.zip') as z:
  for n in z.namelist():
   rel='/'.join(n.split('/')[1:])
   if rel=='LICENSE' or rel.startswith('segment_anything/') and rel.endswith('.py'):
    dest=(ROOT/'vendor'/rel).resolve();assert dest.is_relative_to((ROOT/'vendor').resolve());dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(n))
 dump(ROOT/'source/upstream.json',{'sources':meta,'sam':'Official frozen ViT-B checkpoint, Apache2 repository; no foundation training claim. Source archive and weights hashed; no install outside project.','method_reference':'https://github.com/nv-nguyen/cnos','uploads':False});print('Public acquisition complete',flush=True)
if __name__=='__main__':main()
