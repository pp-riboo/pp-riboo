from PIL import Image
import io,sys,subprocess,urllib.error
import client,worker
img=io.BytesIO()
Image.new('RGB',(120,80),(0,100,50)).save(img,format='PNG')
url=client.URL+'?product=31146&step=truck-01'
try:
    client.request(url,b'invalid')
except urllib.error.HTTPError as e:
    print('invalid',e.code)
    assert e.code==422
else:raise AssertionError()
j=client.request(url,img.getvalue())
print(j,flush=True)
assert j['status']=='queued'
subprocess.run([sys.executable,'inspections/worker.py','--once','--test-unavailable'],check=True)
out=client.request(client.URL+'/'+j['id'])
print(out)
assert out['status']=='unavailable' and out['confidence'] is None
