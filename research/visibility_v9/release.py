"""Allowlisted local release; no raw photos, environment, logs, identities or uploads."""
from common import *
import re,zipfile

def redact(text):
    text=re.sub(r'(?i)[a-z]:[\\/]+Users[\\/]+[^\\/\s"\'<>]+','<USER_HOME>',text)
    for key in ['USERPROFILE','USERNAME','COMPUTERNAME']:
        token=os.environ.get(key)
        if token and len(token)>1:text=re.sub(re.escape(token),'<LOCAL_ID>',text,flags=re.I)
    return text
def main():
    verification=read(ROOT/'verification.json');assert verification['all_checks_passed']
    paths=list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))
    for task in ['lego','adaptation']:
        for ext in ['*.json','*.pt','*.py']:paths.extend((ROOT/'results'/task).glob(ext))
    paths.extend([R.parent/'docs/visibility-v9.md',ROOT/'OPENCV-LICENSE.txt',ROOT/'OPENCV-THIRD-PARTY-LICENSE.txt',ROOT/'requirements-pose.txt',R/'vision_finetune/requirements-gpu.txt',R/'lego_mad_v2/weights/LICENSE-torchvision.txt'])
    paths=sorted(set(paths));assert all(p.is_file() for p in paths)
    for p in paths:
        if p.suffix=='.pt':
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if n.endswith('.pkl'):
                        value=z.read(n).decode('utf-8',errors='ignore')
                        if redact(value)!=value:raise ValueError('Identity in checkpoint metadata; release blocked')
    out=R.parent/'dist';out.mkdir(exist_ok=True);archive=out/'visibility-v9-release.zip';manifest=[]
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in paths:
            data=p.read_bytes()
            if p.suffix!='.pt':data=redact(data.decode('utf-8-sig')).encode('utf-8')
            rel=p.relative_to(R.parent).as_posix();z.writestr(rel,data);manifest.append({'path':rel,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)})
        z.writestr('README.txt','Research candidates only. See docs/visibility-v9.md. Experimental CNN residual-stage fine-tuning and separate known-category Scorpion view-fold adaptation. Standalone v9 regressed overall; retain v8. Adaptation is not unseen-category evaluation. Training requires public raw data and prior artifacts. No guide approver or 3D part identification. No raw media, logs, local package directories, private identities or environments. Inference requires a query and a normal reference photo, plus installed OpenCV/PyTorch. Failed 2D alignment requires retake by default. Training and full verification require separately prepared public datasets and prior artifacts. No uploads. Original licenses remain applicable.\n')
    with zipfile.ZipFile(archive) as z:
        for p in z.namelist():
            if p.endswith('.pt'):continue
            data=z.read(p).decode('utf-8');assert redact(data)==data
    result={'files':manifest,'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,'known_local_identity_matches':0,'raw_media_or_logs_included':False,'uploaded':False,'scope':'allowlisted release and known local identity strings, not a guarantee covering every unknown identifier or entire project'}
    dump(out/'privacy-visibility-v9-report.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))
if __name__=='__main__':main()
