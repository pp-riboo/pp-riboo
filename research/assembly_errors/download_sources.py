"""Download reviewed Apache-2.0 IndustReal sources, never entire normal-image TARs.
This writes only below this script. Full initial download + range sampling is ~1.6 GiB.
"""
from pathlib import Path
import hashlib
import json
import re
import tarfile
import urllib.request

ROOT=Path(__file__).resolve().parent
DATASET='https://data.4tu.nl/file/611adbc7-7935-43a6-8c3f-b2260a508e73/'
LINKS={'anchors.tar':DATASET+'020d85ef-e951-4b89-bbb5-e1a8a7c40374',
       'assembly_states_errors.tar':DATASET+'f5efdbcf-443d-4c4b-8d49-dfac4b2a9c89',
       'train.tar':DATASET+'bb2538a8-929c-4a81-9d25-e7f2d4055191',
       'val.tar':DATASET+'196243a2-0edc-4285-9eb7-4b368c21cbe9',
       'test.tar':DATASET+'f63364e2-2526-4636-bd87-6d52e3601e00'}
SIZES={'train.tar':9655879680,'val.tar':4592240640,'test.tar':11199733760}
MD5={'anchors.tar':'ff7fc4e10c207ca9bac40eb2efc28eb5','assembly_states_errors.tar':'fb2e8551df9b5f97dfba39562e6a4e77'}

def request(url,headers=None):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0',**(headers or {})}),timeout=90)

def main():
    (ROOT/'download-links.json').write_text(json.dumps(LINKS,indent=2),encoding='utf-8')
    for name in MD5:
        path=ROOT/name
        if not path.exists():
            with request(LINKS[name]) as response,path.open('wb') as output:
                while chunk:=response.read(4*1024*1024):output.write(chunk)
        if hashlib.md5(path.read_bytes()).hexdigest()!=MD5[name]:raise ValueError(f'{name}: source checksum differs')
        with tarfile.open(path) as archive:
            for entry in archive:
                if not entry.isfile():continue
                if entry.name.endswith('/labels.json'):
                    (ROOT/(name+'.labels.json')).write_bytes(archive.extractfile(entry).read())
                elif name=='assembly_states_errors.tar' and re.fullmatch(r'\d{2}_[a-z]+_\d+_\d+_\d+\.jpg',Path(entry.name).name):
                    dest=ROOT/'images/errors'/Path(entry.name).name;dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes(archive.extractfile(entry).read())
        print('verified and extracted',name,flush=True)
    for name,size in SIZES.items():
        target=ROOT/(name+'.labels.json')
        if target.exists():continue
        start=(size-32*1024*1024)//512*512
        with request(LINKS[name],{'Range':f'bytes={start}-{size-1}'}) as response:
            if response.status!=206:raise ValueError('Server ignored Range')
            data=response.read(32*1024*1024+512)
        for offset in range(0,len(data)-512,512):
            block=data[offset:offset+512]
            if b'labels.json' not in block[:100]:continue
            try:entry=tarfile.TarInfo.frombuf(block,'utf-8','strict')
            except tarfile.InvalidHeaderError:continue
            blob=data[offset+512:offset+512+entry.size]
            json.loads(blob)
            target.write_bytes(blob)
            break
        if not target.exists():raise ValueError('Labels not found in bounded archive tail')
        print('normal labels only',name,flush=True)

if __name__=='__main__':main()
