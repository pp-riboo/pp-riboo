"""Save official source conditions and inspect a bounded public text sample."""
from pathlib import Path
import urllib.request,json,hashlib
ROOT=Path(__file__).resolve().parent
urls={
 'eca-supp-readme':'https://raw.githubusercontent.com/kaichen-z/SCANet-Supp/master/README.md',
 'mobilebrick-readme':'https://raw.githubusercontent.com/ActiveVisionLab/MobileBrick/main/README.md',
 'foundationpose-license':'https://raw.githubusercontent.com/NVlabs/FoundationPose/main/LICENSE',
 'mrta-sample':'https://datasets-server.huggingface.co/rows?dataset=voxreality%2Fvox_arta_lego_v2&config=default&split=train&offset=0&length=20',
 'eca-hf-search':'https://huggingface.co/api/datasets?search=LEGO-ECA',
}
results=[]
for name,url in urls.items():
 try:
  with urllib.request.urlopen(url,timeout=40) as r:b=r.read(400_001)
  assert len(b)<=400_000
  (ROOT/'sources'/(name+'.txt')).write_bytes(b);results.append(dict(name=name,url=url,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
  print(name,'saved',len(b),flush=True)
 except Exception as e:results.append(dict(name=name,url=url,error=type(e).__name__,code=getattr(e,'code',None)));print(name,type(e).__name__)
(ROOT/'sources/other-source-review.json').write_text(json.dumps(results,indent=2))
