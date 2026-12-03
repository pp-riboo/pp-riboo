"""Download public official DINOv2 artifacts without identities, credentials or tracking."""
from pathlib import Path
import hashlib,json,urllib.request,zipfile,io,sys
ROOT=Path(__file__).resolve().parent

def fetch(url):
    print('Public URL:',url,flush=True)
    request=urllib.request.Request(url,headers={'User-Agent':'public-research-fetch'})
    with urllib.request.urlopen(request,timeout=120) as response:return response.read()

def main():
    weights=ROOT/'weights';vendor=ROOT/'vendor';weights.mkdir(exist_ok=True);vendor.mkdir(exist_ok=True)
    manifest=ROOT/'acquisition.json'
    if manifest.exists():print('Existing acquisition preserved');return
    commit=json.loads(fetch('https://api.github.com/repos/facebookresearch/dinov2/commits/main'))['sha'];url='https://codeload.github.com/facebookresearch/dinov2/zip/'+commit;data=fetch(url);items=[]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        prefix=z.namelist()[0].split('/')[0]+'/'
        for name in z.namelist():
            rel=name.removeprefix(prefix)
            if not rel or name.endswith('/'):continue
            if not(rel.startswith('dinov2/') or rel in ['hubconf.py','LICENSE','MODEL_CARD.md','README.md']):continue
            path=(vendor/rel).resolve()
            if not path.is_relative_to(vendor.resolve()):raise ValueError('Archive path outside project vendor directory')
            path.parent.mkdir(parents=True,exist_ok=True);blob=z.read(name);path.write_bytes(blob);items.append({'path':path.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(blob).hexdigest()})
    model_url='https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth';model=fetch(model_url);target=weights/'dinov2_vits14_reg4_pretrain.pth';target.write_bytes(model)
    result={'official_repository':'https://github.com/facebookresearch/dinov2','source_commit':commit,'source_archive_url':url,'source_archive_sha256':hashlib.sha256(data).hexdigest(),'source_files':items,'weights_url':model_url,'weights_sha256':hashlib.sha256(model).hexdigest(),'weights_bytes':len(model),'model':'DINOv2ViT-S/14withregisters','license':'Apache-2.0 for standard DINOv2S/B/L/g per official model card; notXRay/CellDINO','personal_information_submitted':False,'uploaded':False}
    manifest.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='source_files'},indent=2))
if __name__=='__main__':
    try:main()
    except Exception as e:print('Public acquisition failed:',type(e).__name__,getattr(e,'code',''));sys.exit(1)
