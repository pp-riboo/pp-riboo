from pathlib import Path
import urllib.request,json,hashlib
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'sources';OUT.mkdir(exist_ok=True)
urls={
 'megapose-pyproject':'https://raw.githubusercontent.com/megapose6d/megapose6d/master/pyproject.toml',
 'megapose-setup':'https://raw.githubusercontent.com/megapose6d/megapose6d/master/setup.cfg',
 'megapose-license':'https://raw.githubusercontent.com/megapose6d/megapose6d/master/LICENSE',
 'megapose-download':'https://raw.githubusercontent.com/megapose6d/megapose6d/master/src/megapose/scripts/download.py',
 'megapose-rclone':'https://raw.githubusercontent.com/megapose6d/megapose6d/master/rclone.conf',
 'scanet-readme':'https://raw.githubusercontent.com/Yaser-wyx/SCANet/master/README.md',
 'scanet-license':'https://raw.githubusercontent.com/Yaser-wyx/SCANet/master/LICENSE',
 'scanet-tree':'https://api.github.com/repos/Yaser-wyx/SCANet/git/trees/master?recursive=1',
 'lego3d-tree':'https://huggingface.co/api/datasets/egnch/lego-3d/tree/main',
 'mrta-tree':'https://huggingface.co/api/datasets/voxreality/vox_arta_lego_v2/tree/main'}
manifest=[]
for name,url in urls.items():
 try:
  data=urllib.request.urlopen(url,timeout=40).read();(OUT/(name+'.txt')).write_bytes(data);manifest.append(dict(name=name,url=url,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()));print(name,len(data),flush=True)
 except Exception as e:print(name,type(e).__name__,flush=True)
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
