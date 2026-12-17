"""Join official element numbers to the local 31146 inventory. No images, user input, cookies or API credentials."""
from inventory19 import *
import csv,io,urllib.request,urllib.error,hashlib,gzip,ssl
from urllib.parse import urlparse
PUBLIC19=HOME19/'elements.json'
BODY19=R/'body31146/private'
CSV19='https://cdn.rebrickable.com/media/downloads/elements.csv.gz'
class CdnOnly19(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,hdrs,newurl):
        link=urlparse(newurl)
        if link.scheme!='https'or link.hostname not in ('cdn.rebrickable.com','rebrickable.com','www.rebrickable.com'):return None
        if not link.path.endswith('/elements.csv.gz') or link.username or link.password:return None
        return super().redirect_request(req,fp,code,msg,hdrs,newurl)
def csv19():
    with urllib.request.build_opener(CdnOnly19).open(urllib.request.Request(CSV19),timeout=55)as resp:
        assert resp.status==200
        data=resp.read(16000001)
    assert len(data)<16000001 and data[:2]==b'\x1f\x8b'
    with gzip.GzipFile(fileobj=io.BytesIO(data))as f:table=f.read(45000001)
    assert len(table)<45000001
    rows=csv.DictReader(io.StringIO(table.decode('utf-8-sig')))
    assert set(rows.fieldnames)>={'element_id','part_num','color_id'}
    return rows,hashlib.sha256(data).hexdigest()
def parse19(rows,stamp):
    inventory=check19()['inventory']
    table={}
    for r in rows:
        k=r['element_id']
        if k not in inventory:continue
        p,c,d=(r['part_num'],r['color_id'],r.get('design_id',''))
        assert re.fullmatch(r'[0-9a-z]{2,14}',p)and re.fullmatch('[0-9]+',c)and re.fullmatch('[0-9a-z]{0,14}',d)
        assert k not in table
        table[k]={'part':p,'color':c,'design':d}
    assert len(table)>=100
    return dict(site=CSV19,source_sha256=stamp,links=table,held=sha09(RETRIEVED19),note='Only numeric and catalogue identifiers for the elements in the official manual are retained. No other inventory rows, names or images. Quantity always comes from each callout.')
if __name__=='__main__':
    if PUBLIC19.exists():print('already checked',len(read09(PUBLIC19)['links']))
    else:
        try:dataset=csv19()
        except(urllib.error.URLError,OSError,ValueError)as e:
            print('anonymous public catalogue unavailable',getattr(e,'code',type(e).__name__));sys.exit(1)
        meta=parse19(*dataset)
        frozen_file(PUBLIC19,meta)
        print('matched in Rebrickable',len(meta['links']))
