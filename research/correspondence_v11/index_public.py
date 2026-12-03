"""Inspect public dataset indexes without authentication or personal headers."""
import json,urllib.request,importlib.util,zipfile,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    spec=importlib.util.spec_from_file_location('remotezip',ROOT.parent/'lego_mad/download_subset.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    url='https://drive.usercontent.google.com/download?id=1XlW5v_PCXMH49RSKICkskKjd2A5YDMQq&export=download&confirm=t'
    remote=m.RemoteZipReader(url)
    with zipfile.ZipFile(remote) as z:
        rows=[{'name':i.filename,'bytes':i.file_size,'compressed_bytes':i.compress_size,'crc32':i.CRC,'offset':i.header_offset,'compress_type':i.compress_type} for i in z.infolist() if not i.is_dir()]
    (ROOT/'sim-index.json').write_text(json.dumps({'url':url,'zip_bytes':remote.length,'members':rows},indent=2),encoding='utf-8')
    print('SIM index',len(rows),'sample',[r['name'] for r in rows[:12]],flush=True)
    url='https://huggingface.co/api/datasets/nathankimnguyen412/houdini-lego-sdg/tree/main?recursive=true&limit=1000'
    with urllib.request.urlopen(url,timeout=60) as f:rows=json.load(f)
    (ROOT/'sdg-index.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');print('SDG index',[(r['path'],r.get('size')) for r in rows[:15]],flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:print(type(e).__name__,getattr(e,'code',''),flush=True);sys.exit(1)
