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
PY=ROOT/'.venv39/bin/python'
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
def prepare():
    ensure(ROOT)
    if not PY.exists():cmd(sys.executable,'-m','venv',ROOT/'.venv39')
    cmd(PY,'-c',"import sys; assert sys.version_info[:2]==(3,9)")
    cmd(PY,'-m','pip','install','--only-binary=:all:','torch==2.6.0','--index-url','https://download.pytorch.org/whl/cu124')
    cmd(PY,'-m','pip','install','--only-binary=:all:','-r','Core/requirements.txt')
def gpu_env(index):
    gpu=subprocess.check_output(['nvidia-smi','-i',index,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    if not re.fullmatch('GPU-[a-fA-F0-9-]+',gpu):raise ValueError('GPU')
    return dict(CUDA_VISIBLE_DEVICES=gpu,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
def activate(env):
    if not active() or DROP.exists() or DROP.is_symlink():raise RuntimeError('Need active V5 and no V6 override')
    if not re.fullmatch(r'[/a-zA-Z0-9_.-]+',str(ROOT)):raise RuntimeError('Use a simple path without spaces')
    if ctl('show',UNIT,'-p','WorkingDirectory','--value')!=str(OLD) or 'bridge.py run' not in ctl('show',UNIT,'-p','ExecStart','--value'):
        raise RuntimeError('Unexpected original service, V5 unchanged')
    body=SIG+'[Service]\nExecStart=\nExecStart='+str(PY)+' -I -B -u '+str(ROOT/'bridge6.py')+' run\n'
    body+=''.join('Environment='+k+'='+v+'\n' for k,v in env.items())
    DROP.parent.mkdir(parents=True,exist_ok=True)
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
    ap.add_argument('action',choices=['install','check','apply','status','rollback'])
    ap.add_argument('--gpu',default='1',help='Use the GPU assigned to this team')
    a=ap.parse_args()
    if sys.platform!='linux' or os.getuid()==0:raise RuntimeError('Run as the Linux worker account without sudo')
    os.umask(0o077)
    if a.action=='rollback':return rollback()
    if a.action=='status':
        print('active',active(),'V6 configured',owned(),'V6 command',str(ROOT/'bridge6.py') in ctl('show',UNIT,'-p','ExecStart','--value'))
        return
    if sys.version_info[:2]!=(3,9):raise RuntimeError('Use Python 3.9')
    if a.action=='install':prepare()
    ensure(ROOT)
    env=gpu_env(a.gpu)
    os.environ.update(env)
    cmd(sys.executable,'-I','-B',ROOT/'bridge6.py','verify')
    cmd(PY,'-I','-B',ROOT/'run6.py','check')
    if a.action in ('apply','install'):activate(env)
if __name__=='__main__':main()
