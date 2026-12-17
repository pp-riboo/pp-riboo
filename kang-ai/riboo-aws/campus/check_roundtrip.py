"""Send one synthetic test to the deployed 31146 worker. Run from the Mac."""
from PIL import Image,ImageDraw
import io,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inspections'))
import client

def main():
    image=Image.new('RGB',(512,512),'white')
    draw=ImageDraw.Draw(image)
    draw.rectangle((140,180,370,320),fill='#486e99')
    draw.ellipse((185,225,230,270),fill='#aaccee')
    buf=io.BytesIO()
    image.save(buf,'PNG')
    job=client.request(client.URL+'?product=31146&step=truck-01',buf.getvalue())
    print(job,flush=True)
    for _ in range(75):
        time.sleep(3)
        result=client.request(client.URL+'/'+job['id'])
        if result['status']!=job['status']:
            print(result,flush=True)
        if result['status'] not in ('queued','running'):
            return
        job=result
    raise SystemExit('No terminal status in 225s')

if __name__=='__main__':
    main()
