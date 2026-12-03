"""Keep only the University's cover assembly image, not any third-party example photos."""
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
import pymupdf
from PIL import Image

HERE=Path(__file__).resolve().parent
URL='https://blogs.ed.ac.uk/ada-lovelace-day/wp-content/uploads/sites/11464/2015/10/LEGO_case.pdf'
if __name__=='__main__':
    raw=urlopen(URL,timeout=40).read()
    doc=pymupdf.open(stream=raw,filetype='pdf');page=doc[0]
    for item in page.get_images():
        xref,mask=item[:2];rect=page.get_image_rects(xref)[0]
        if xref!=148:continue
        pi=Image.open(io.BytesIO(doc.extract_image(xref)['image'])).convert('RGB');pi.info.clear()
        if mask:
            alpha=Image.open(io.BytesIO(doc.extract_image(mask)['image'])).convert('L');pi=Image.composite(pi,Image.new('RGB',pi.size,'white'),alpha)
        out=HERE/'sources'/'ed-case.png';pi.save(out)
        print('image',xref,mask,pi.size,rect)
        output=dict(source_pdf=URL,pdf_sha256=hashlib.sha256(raw).hexdigest(),page=1,xref=xref,smask=mask,size=pi.size,path='sources/ed-case.png',sha256=hashlib.sha256(out.read_bytes()).hexdigest()); (HERE/'edinburgh-source.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
