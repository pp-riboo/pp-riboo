from pathlib import Path
import urllib.request,json,zipfile,io,hashlib
ROOT=Path(__file__).resolve().parent
def get(url):return urllib.request.urlopen(url,timeout=60)
url='https://codeload.github.com/megapose6d/megapose6d/zip/refs/heads/master'
with get(url) as response:data=response.read(60_000_000)
assert len(data)<60_000_000
dest=ROOT/'vendor';dest.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(data)) as z:
 for info in z.infolist():
  target=(dest/info.filename).resolve();assert target.is_relative_to(dest.resolve())
  if info.is_dir():target.mkdir(parents=True,exist_ok=True)
  else:
   target.parent.mkdir(parents=True,exist_ok=True);payload=z.read(info)
   if info.filename.endswith('rclone.conf'):payload=b'[inria_data]\ntype = http\nurl = https://www.paris.inria.fr/archive_ylabbeprojectsdata/megapose\n'
   target.write_bytes(payload)
(ROOT/'sources/megapose-archive.json').write_text(json.dumps(dict(url=url,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),public_upstream_drive_token_discarded=True),indent=2))
# Only the public HTTP endpoint is used; no Drive tokens or local credentials.
p=ROOT/'sources/megapose-rclone.txt';p.write_text('[inria_data]\ntype = http\nurl = https://www.paris.inria.fr/archive_ylabbeprojectsdata/megapose\n')
for name,url in {
 'model-index':'https://www.paris.inria.fr/archive_ylabbeprojectsdata/megapose/megapose-models/',
 'eca-download':'https://drive.usercontent.google.com/download?id=1gbLhaOiUsnfuYrKHe5TAd3IlUteya267&export=download',
 'eca-view':'https://drive.google.com/file/d/1gbLhaOiUsnfuYrKHe5TAd3IlUteya267/view'
}.items():
 try:
  with get(url) as response:
   header=dict(status=response.status,length=response.headers.get('Content-Length'),type=response.headers.get('Content-Type'),ranges=response.headers.get('Accept-Ranges'));data=response.read(500_000)
  (ROOT/'sources'/(name+'.txt')).write_bytes(data);print(name,header,flush=True)
 except Exception as e:print(name,type(e).__name__,flush=True)
