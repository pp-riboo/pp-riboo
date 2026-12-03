import urllib.request,json
from pathlib import Path
root=Path(__file__).resolve().parent
for repo in ['ZEISS/PIXIE-dataset','tanamujaya/lego_assembly_detection']:
 url='https://api.github.com/repos/'+repo+'/git/trees/main?recursive=1'
 try:
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'public-research-audit'}),timeout=45) as r:d=json.load(r)
  (root/'source'/(repo.split('/')[1]+'-tree.json')).write_text(json.dumps(d),encoding='utf-8')
  files=[x for x in d.get('tree',[]) if x['type']=='blob'];print(repo,'files',len(files),'bytes',sum(x.get('size',0) for x in files),'images',sum(x['path'].lower().endswith(('.jpg','.png','.jpeg')) for x in files),'truncated',d.get('truncated'))
  print([x['path'] for x in files if x['path'].lower().endswith(('.obj','.ply','.stl','.json'))][:25])
 except Exception as e:print(repo,type(e).__name__,getattr(e,'code',''))
