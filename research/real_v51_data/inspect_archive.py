"""Inspect the authenticated-by-CRC public ZIP central directory, anonymously."""
import hashlib
import io
import json
import re
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
HTML = HERE.parent / 'vision_v46_data/tagged.html'
URL = 'https://mostwiedzy.pl/en/open-research-data/tagged-images-with-lego-bricks,202309140833448152311-0/download'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(name, value):
    (HERE/name).write_text(json.dumps(value, indent=2), encoding='utf-8')


class HttpRanges(io.RawIOBase):
    def __init__(self, url, size, budget=95_000_000):
        self.url, self.size, self.budget = url, size, budget
        self.offset = self.bytes_read = 0
        self.direct_url = None

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, self.size)[whence] + offset
        return self.offset

    def tell(self):
        return self.offset

    def seekable(self):
        return True

    def read(self, n=-1):
        count = min(self.size-self.offset, n if n >= 0 else self.size-self.offset)
        if count <= 0:
            return b''
        if count > 10_000_000 or self.bytes_read + count > self.budget:
            raise RuntimeError('Range too large or total budget reached')
        start, end = self.offset, self.offset+count-1
        req = urllib.request.Request(self.direct_url or self.url, headers={'Range':f'bytes={start}-{end}'})
        with urllib.request.urlopen(req, timeout=30) as resp:
            if resp.status != 206 or resp.headers.get('Content-Range') != f'bytes {start}-{end}/{self.size}':
                raise ValueError('Expected exact bounded public range')
            self.direct_url = resp.geturl()
            data = resp.read(count+1)
        if len(data) != count:
            raise RuntimeError('Invalid range length')
        self.bytes_read += count
        self.offset += count
        return data


def archive():
    metadata = [json.loads(v) for v in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>',HTML.read_text(encoding='utf-8'),re.S)]
    descriptor = next(v for v in metadata if v.get('name') == 'Tagged images with LEGO bricks')
    assert descriptor['license'] == 'https://creativecommons.org/licenses/by/4.0'
    assert descriptor['distribution']['contentUrl'] == URL
    source = HttpRanges(URL,int(descriptor['distribution']['contentSize']))
    return source, zipfile.ZipFile(source)


def member(source, info):
    source.seek(info.header_offset)
    length= min(source.size-info.header_offset, 4096+info.compress_size)
    blob = source.read(length)
    assert blob[:4] == b'PK\x03\x04'
    n,e=struct.unpack_from('<HH',blob,26)
    assert 30+n+e <= 4096
    raw=blob[30+n+e:30+n+e+info.compress_size]
    data=zlib.decompress(raw,-15) if info.compress_type==8 else raw
    assert len(data)==info.file_size and (zlib.crc32(data)&0xffffffff)==info.CRC
    return data


def main():
    source,zf=archive()
    entries=zf.infolist()
    print('total entries',len(entries),'examples', [i.filename for i in entries[:10]])
    write('inventory.json',[dict(name=i.filename,size=i.file_size,compressed=i.compress_size,offset=i.header_offset,crc=i.CRC) for i in entries if not i.is_dir()])
    print('directory bytes',source.bytes_read)


if __name__=='__main__':
    main()
