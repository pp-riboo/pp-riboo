"""Read the public ZIP directory and small license/schema files only."""
from pathlib import Path
import importlib.util,json,zipfile,re,urllib.parse,hashlib
ROOT=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('ranges',ROOT.parent/'lego_mad/download_subset.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
html=(ROOT/'sources/eca-download.txt').read_text()
url='https://drive.usercontent.google.com/download?'+urllib.parse.urlencode(dict(re.findall(r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"',html)))
r=m.RemoteZipReader(url)
with zipfile.ZipFile(r) as z:
    rows=[dict(name=i.filename,size=i.file_size,compressed=i.compress_size,crc=i.CRC,offset=i.header_offset) for i in z.infolist()]
    (ROOT/'sources/eca-index.json').write_text(json.dumps(dict(bytes=r.length,rows=rows),indent=2))
    licenses=[i for i in z.infolist() if any(x in Path(i.filename).name.lower() for x in ['license','readme','terms']) and i.file_size<200_000]
    for i in licenses[:20]:
        data=z.read(i);p=ROOT/'sources'/('eca-'+hashlib.sha256(i.filename.encode()).hexdigest()[:10]+'.txt');p.write_bytes(data)
    print(json.dumps(dict(entries=len(rows),archive_bytes=r.length,directory_bytes=r.transferred,license_files=[i.filename for i in licenses],example=rows[:15]),indent=2),flush=True)
