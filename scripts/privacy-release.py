"""Sanitize Codex-created logs and prepare an allowlisted research release.

No uploads. Never scans or changes unrelated directories. Dataset-author credits
are preserved; local account/host identifiers and home paths are not published.
"""
import argparse,hashlib,json,os,re,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TOKENS=[v for v in (os.environ.get('USERPROFILE'),os.environ.get('USERNAME'),os.environ.get('COMPUTERNAME')) if v and len(v)>1]
def redact(text):
    text=re.sub(r'(?i)[a-z]:[\\/]+Users[\\/]+[^\\/\s"\'<>]+','<USER_HOME>',text)
    for token in sorted(TOKENS,key=len,reverse=True):text=re.sub(re.escape(token),'<LOCAL_ID>',text,flags=re.I)
    return text
def clean_logs():
    changed=[]
    for p in (ROOT/'logs').glob('*.log'):
        raw=p.read_bytes()
        encoding='utf-16' if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig'
        try:text=raw.decode(encoding)
        except UnicodeError:continue
        clean=redact(text)
        if clean!=text:p.write_text(clean,encoding='utf-8');changed.append(p.relative_to(ROOT).as_posix())
    return changed
def candidates(improved=False,target_errors=False):
    if target_errors:
        base=ROOT/'research/target_errors_v3'
        paths=list(base.glob('*.py'))+list(base.glob('*.json'))
        for ext in ['*.py','*.json','*.pt']:paths.extend((base/'results/lego').glob(ext))
        paths.extend(ROOT/p for p in ['research/vision_finetune/train.py','research/vision_finetune/requirements-gpu.txt','research/lego_mad_v2/weights/LICENSE-torchvision.txt','docs/target-error-training.md','docs/target-error-capture.md','docs/privacy-release.md','capture/templates/target-errors-v3.example.json','scripts/privacy-release.py'])
        return sorted(set(p for p in paths if p.is_file()))
    paths=[]
    for folder in ['research/vision_finetune','research/domain_expansion','research/lego_mad_v2','research/lego_mad']:
        paths.extend((ROOT/folder).glob('*.py'))
    paths.extend([ROOT/'scripts/privacy-release.py',ROOT/'docs/vision-finetuning.md',ROOT/'docs/domain-expansion.md',ROOT/'docs/capture-plan.md',ROOT/'docs/privacy-release.md'])
    for task in ['origami','lego']:
        base=ROOT/'research/vision_finetune/results'/task
        paths.extend(base.glob('*.json'))
        paths.extend(base.glob('*.pt'))
    paths.extend([ROOT/'research/vision_finetune/protocol.json',ROOT/'research/vision_finetune/verification.json',ROOT/'research/vision_finetune/baseline-parity.json',ROOT/'research/vision_finetune/requirements-gpu.txt',ROOT/'research/lego_mad_v2/weights/LICENSE-torchvision.txt'])
    if improved:
        paths=[p for p in paths if p.suffix!='.pt']
        base=ROOT/'research/vision_improvement_v2'
        paths.extend(base.glob('*.py'));paths.extend(base.glob('*.json'))
        paths.append(ROOT/'docs/vision-improvement-v2.md')
        for task in ['origami','lego']:
            folder=base/'results'/task
            paths.extend(folder.glob('*.json'));paths.extend(folder.glob('*.py'))
            if task=='lego':paths.extend(folder.glob('*.pt'))
            elif (folder/'comparison.json').exists():
                selected=json.loads((folder/'comparison.json').read_text(encoding='utf-8'))['selected']
                paths.append(folder/(selected+'.pt'))
    return sorted(set(p for p in paths if p.is_file()))
def export(improved=False,target_errors=False):
    if improved and target_errors:raise ValueError('Select one release version')
    out=ROOT/'dist';out.mkdir(exist_ok=True);archive=out/('target-errors-v3-release.zip' if target_errors else 'vision-improvement-v2-release.zip' if improved else 'vision-research-release.zip')
    report=[];selected=candidates(improved,target_errors);allowed={p.resolve() for p in selected}
    # Fail before creating an archive if known identity bytes appear in model metadata.
    for p in selected:
        if p.suffix=='.pt':
            with zipfile.ZipFile(p) as z:
                for info in z.infolist():
                    if info.filename.endswith('.pkl'):
                        data=z.read(info).decode('utf-8',errors='ignore')
                        if redact(data)!=data:raise RuntimeError('Local identifier in model metadata; release blocked')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in selected:
            name=p.relative_to(ROOT).as_posix();data=p.read_bytes()
            if p.suffix!='.pt':
                text=redact(data.decode('utf-8-sig'))
                if p.suffix=='.md':
                    def link(match):
                        label,target=match.group(1),match.group(2)
                        if target.startswith(('https://','http://','#')):return match.group(0)
                        return match.group(0) if (p.parent/target.split('#')[0]).resolve() in allowed else label+' (별도 원본 프로젝트 자료)'
                    text=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',link,text)
                data=text.encode('utf-8')
            z.writestr(name,data);report.append({'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
        report_doc='docs/target-error-training.md' if target_errors else 'docs/vision-improvement-v2.md' if improved else 'docs/vision-finetuning.md'
        z.writestr('README.txt','Research-only release. See '+report_doc+' and docs/privacy-release.md. Saved-model inference is included. Retraining and full verification require separately prepared public datasets and earlier baseline assets. No raw data, environments, caches, logs, credentials or account information included. Not an assembly approval model. Dataset and pretrained-weight license conditions remain applicable.\n')
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith('.pt'):continue
            text=z.read(name).decode('utf-8')
            if redact(text)!=text:raise RuntimeError('Identity scan failed')
    result={'scope':'allowlisted research release only; not a claim about every local or third-party file','uploaded':False,'known_local_identity_matches':0,'raw_data_included':False,'environment_or_logs_included':False,'files':report,'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest()}
    (out/('privacy-target-errors-v3-report.json' if target_errors else 'privacy-improvement-v2-report.json' if improved else 'privacy-report.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'release_files':len(report),'known_local_identity_matches':0,'uploaded':False}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--clean-generated-logs',action='store_true');p.add_argument('--export',action='store_true');p.add_argument('--improved',action='store_true');p.add_argument('--target-errors',action='store_true');a=p.parse_args()
    if a.clean_generated_logs:print(json.dumps({'sanitized_generated_logs':clean_logs()},ensure_ascii=False))
    if a.export:export(a.improved,a.target_errors)
