"""Use only on the department Linux worker, under its service account."""
import argparse,os,sys,subprocess,time,re,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from assets import ensure
ROOT=Path(__file__).resolve().parent
OLD=Path.home()/'lego-ai/service/v5/aws-r3'
UNIT='riboo-aws-r3.service'
DROP=Path.home()/'.config/systemd/user'/(UNIT+'.d')/'90-riboo-v6.conf'
SIG='# RIBOO v6 '+str(ROOT)+'\n'
PY=Path(sys.executable).resolve()
def cmd(*args):
    subprocess.run(list(map(str,args)),check=True,cwd=ROOT)
def ctl(*args):
    return subprocess.check_output(['systemctl','--user',*args],text=True).strip()
def owned():
    return not DROP.is_symlink() and DROP.is_file() and DROP.read_text().startswith(SIG)
def active():
    return ctl('show',UNIT,'-p','ActiveState','--value')=='active'
def restart():
    ctl('daemon-reload')
    ctl('restart',UNIT)
    for _ in range(6):
        time.sleep(2)
        if not active():raise RuntimeError('Bridge failed startup')
def rollback():
    if not owned():raise RuntimeError('No override from this package')
    DROP.unlink()
    restart()
    print('V5 restored')
def reuse(source):
    import json
    from assets import sha
    for name,digest in json.loads((ROOT/'files.json').read_bytes()).items():
        if not name.startswith('Core/') or (ROOT/name).exists():continue
        old=source/name
        if not old.is_file() or old.is_symlink() or sha(old)!=digest:
            raise ValueError('Prior Core verification failed: '+name)
        target=ROOT/name
        target.parent.mkdir(parents=True,exist_ok=True)
        with old.open('rb') as inp,target.open('xb') as out:shutil.copyfileobj(inp,out)
def previous():
    if not DROP.is_file() or DROP.is_symlink():raise RuntimeError('No previous V6 config')
    text=DROP.read_text()
    path=text.splitlines()[0].removeprefix('# RIBOO v6 ')
    if not re.fullmatch(r'/[a-zA-Z0-9_./-]+',path) or not text.startswith('# RIBOO v6 '+path+'\n[Service]\nExecStart=\n'):
        raise RuntimeError('Unknown override, unchanged')
    if Path(path).resolve()==ROOT or Path.home() not in Path(path).resolve().parents:
        raise RuntimeError('Use a separate checkout under HOME')
    if ' '+path+'/bridge6.py run\n' not in text or path+'/bridge6.py run' not in ctl('show',UNIT,'-p','ExecStart','--value'):
        raise RuntimeError('Different active command, unchanged')
    return text
def gpu_env(index):
    gpu=subprocess.check_output(['nvidia-smi','-i',index,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    if not re.fullmatch('GPU-[a-fA-F0-9-]+',gpu):raise ValueError('GPU')
    return dict(CUDA_VISIBLE_DEVICES=gpu,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
def activate(env,upgrade=False):
    prior=previous() if upgrade else None
    if not active() or (DROP.exists() and not upgrade) or DROP.is_symlink():raise RuntimeError('Need active V5 and no V6 override')
    if not re.fullmatch(r'[/a-zA-Z0-9_.-]+',str(ROOT)):raise RuntimeError('Use a simple path without spaces')
    if ctl('show',UNIT,'-p','WorkingDirectory','--value')!=str(OLD) or (not upgrade and 'bridge.py run' not in ctl('show',UNIT,'-p','ExecStart','--value')):
        raise RuntimeError('Unexpected original service, V5 unchanged')
    if not re.fullmatch(r'[/a-zA-Z0-9_.-]+',str(PY)):raise RuntimeError('Unsupported Python path')
    body=SIG+'[Service]\nExecStart=\nExecStart='+str(PY)+' -I -B -u '+str(ROOT/'bridge6.py')+' run\n'
    body+=''.join('Environment='+k+'='+v+'\n' for k,v in env.items())
    DROP.parent.mkdir(parents=True,exist_ok=True)
    if upgrade:
        if previous()!=prior:raise RuntimeError('Configuration changed')
        import tempfile
        with tempfile.NamedTemporaryFile('w',dir=DROP.parent,delete=False) as f:f.write(body)
        os.replace(f.name,DROP)
    else:
        with DROP.open('x') as f:f.write(body)
    try:
        restart()
        if str(ROOT/'bridge6.py') not in ctl('show',UNIT,'-p','ExecStart','--value'):raise RuntimeError('Override inactive')
    except BaseException:
        rollback()
        raise
    print('V6 bridge active. Inspect one real request and check status.')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['install','upgrade','check','apply','status','rollback'])
    ap.add_argument('--reuse',type=Path,help='Prior V6 folder to read verified model data from')
    ap.add_argument('--gpu',help='Use the GPU assigned to this team')
    a=ap.parse_args()
    if sys.platform!='linux' or os.getuid()==0:raise RuntimeError('Run as the Linux worker account without sudo')
    os.umask(0o077)
    if a.action=='rollback':return rollback()
    if a.action=='status':
        print('active',active(),'V6 configured',owned(),'V6 command',str(ROOT/'bridge6.py') in ctl('show',UNIT,'-p','ExecStart','--value'))
        return
    if sys.version_info[:2]!=(3,9):raise RuntimeError('Use Python 3.9')
    from run6 import check_runtime
    check_runtime()
    if a.gpu=='current':
        matches=re.findall(r'^Environment=CUDA_VISIBLE_DEVICES=(GPU-[a-fA-F0-9-]+)$',previous(),re.M)
        if len(matches)!=1:raise RuntimeError('Confirm assigned GPU')
        a.gpu=matches[0]
    elif a.gpu is None or not a.gpu.isdigit():raise RuntimeError('Set --gpu to the assigned GPU number')
    if a.action=='upgrade':previous()
    if a.reuse:reuse(a.reuse)
    ensure(ROOT)
    env=gpu_env(a.gpu)
    os.environ.update(env)
    cmd(sys.executable,'-I','-B',ROOT/'bridge6.py','verify')
    cmd(PY,'-I','-B',ROOT/'run6.py','check')
    cmd(PY,'-I','-B',ROOT/'probe61.py')
    if a.action in ('apply','install','upgrade'):activate(env,a.action=='upgrade')
if __name__=='__main__':main()
