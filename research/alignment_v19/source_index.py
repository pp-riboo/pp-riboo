"""Public dataset metadata only; no credentials or user information."""
import json,urllib.request,zipfile,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'lego_mad'))
from download_subset import RemoteZipReader
def main():
 urls={'README.md':'https://raw.githubusercontent.com/ActiveVisionLab/MobileBrick/main/README.md','LICENSE':'https://raw.githubusercontent.com/ActiveVisionLab/MobileBrick/main/LICENSE','project.html':'https://code.active.vision/MobileBrick/'}
 for name,url in urls.items():
  with urllib.request.urlopen(url,timeout=40) as f:b=f.read(2_000_000)
  (ROOT/'source'/name).write_bytes(b)
 url='https://www.robots.ox.ac.uk/~victor/data/MobileBrick/MobileBrick_Mar23.zip';remote=RemoteZipReader(url)
 with zipfile.ZipFile(remote) as z:rows=[{'name':i.filename,'size':i.file_size,'compressed':i.compress_size,'offset':i.header_offset,'crc':i.CRC,'compression':i.compress_type} for i in z.infolist() if not i.is_dir()]
 (ROOT/'source/mobilebrick-index.json').write_text(json.dumps({'url':url,'zip_bytes':remote.length,'rows':rows},indent=2))
 from collections import Counter
 print('archive bytes',remote.length,'members',len(rows));print('sequences',Counter('/'.join(x['name'].split('/')[:3]) for x in rows));print('documents',[x['name'] for x in rows if x['name'].lower().endswith(('.md','.pdf')) or 'license' in x['name'].lower()]);print('index saved',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:print('Metadata acquisition failed',type(e).__name__,getattr(e,'code',''),flush=True);raise SystemExit(1)
