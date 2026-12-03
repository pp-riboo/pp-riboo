"""Real local GPU job; generated image has no assembly/pose ground truth."""
from pathlib import Path
import json,time,httpx as requests
ROOT=Path(__file__).resolve().parents[1]
base='http://127.0.0.1:8038'
image=ROOT/'output/imagegen/guide38/car-oblique.png'
with image.open('rb') as f:
    r=requests.post(base+'/v1/photo-alignment',files={'image':('probe.png',f,'image/png')},data={'model_key':'car-step-21'},timeout=30)
r.raise_for_status();job=r.json();start=time.monotonic()
while job['state'] in ('queued','running') and time.monotonic()-start<600:
    time.sleep(2);r=requests.get(base+'/v1/photo-alignment/'+job['id'],timeout=15);r.raise_for_status();job=r.json()
assert job['state']=='complete',job['state']
assert job['pose']['can_advance'] is False
assert job['pose']['status'] in ('candidate','manual_required')
assert not list((ROOT/'server/var-guide38/photo-alignment-tmp').iterdir())
result=dict(state=job['state'],status=job['pose']['status'],source=job['pose']['source'],can_advance=False,
            image_origin='imagegen',ground_truth_available=False,temporary_images_deleted=True,
            seconds=round(time.monotonic()-start,2),physical_ar_verified=False)
(ROOT/'docs/guide38-api.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
