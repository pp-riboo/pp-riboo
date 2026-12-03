"""Bounded anonymous public metadata checks. No credentials or user identifiers."""
from pathlib import Path
import urllib.request,urllib.error,json,hashlib,concurrent.futures
ROOT=Path(__file__).resolve().parent
URLS={
 'kaggle-view':'https://www.kaggle.com/api/v1/datasets/view/tanakamujaya/lego-assembly-detection-dataset',
 'kaggle-search':'https://www.kaggle.com/api/v1/datasets/list?search=lego-assembly-detection-dataset',
 'pcad-tree':'https://api.github.com/repos/tmdt-buw/pcad-dataset/git/trees/master?recursive=1',
 'pcad-issues':'https://api.github.com/repos/tmdt-buw/pcad-dataset/issues?state=all',
 'pcad-drive':'https://drive.google.com/drive/folders/13ryvR4XNhJHqDAsKGM_QEkrHOTWrj_7f',
 'scanet-readme':'https://raw.githubusercontent.com/Yaser-wyx/SCANet/master/README.md',
 'scanet-issues':'https://api.github.com/repos/Yaser-wyx/SCANet/issues?state=all',
 'kaggle-repo-tree':'https://api.github.com/repos/tanamujaya/lego_assembly_detection/git/trees/main?recursive=1',
 'pureland-card':'https://huggingface.co/datasets/mayaweiz/PurelandFold/raw/main/README.md',
 'mad-readme':'https://raw.githubusercontent.com/EricLee0224/PAD/main/README.md',
}
def get(item):
 name,url=item
 try:
  request=urllib.request.Request(url,headers={'User-Agent':'DatasetResearch/1.0'})
  with urllib.request.urlopen(request,timeout=35) as response:body=response.read(3_000_001);code=response.status;ctype=response.headers.get('Content-Type','')
  if len(body)>3_000_000:return dict(name=name,url=url,status=code,error='metadata_over_bound')
  # Raw public pages are metadata only, no signed download URLs intentionally emitted.
  path=ROOT/(name+'.txt');path.write_bytes(body)
  return dict(name=name,url=url,status=code,bytes=len(body),content_type=ctype,sha256=hashlib.sha256(body).hexdigest(),file=path.name)
 except Exception as error:return dict(name=name,url=url,error=type(error).__name__,status=getattr(error,'code',None))
if __name__=='__main__':
 ROOT.mkdir(exist_ok=True);rows=list(concurrent.futures.ThreadPoolExecutor(max_workers=5).map(get,URLS.items()));(ROOT/'probe-results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');print(json.dumps(rows))
