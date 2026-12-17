"""Team-only V5 handoff. No package installs, shell edits, or service file edits."""
import argparse,os,re,sys,subprocess,time,shutil,json,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from assets import sha,ensure
from run5 import check_runtime
UNIT='riboo-aws-r3.service'
DROP=Path.home()/'.config/systemd/user'/(UNIT+'.d')/'90-riboo-v6.conf'
OLD=Path.home()/'lego-ai/service/v5/aws-r3'
KNOWN={'c5dc4ffa94464b654c3df89cf082faea30d3acd815a94f2f0f073d1eefef3293','8c22330e0b859f6216999e86a7fbcb9eb09e752a482aec22cf9f834397e242aa'}
PY=Path(sys.executable).resolve()

def ctl(*args):
    return subprocess.check_output(['systemctl','--user',*args],text=True).strip()
def prop(key):return ctl('show',UNIT,'-p',key,'--value')
def current():
    if not DROP.is_file() or DROP.is_symlink():raise RuntimeError('Expected previous project launcher')
    raw=DROP.read_text()
    path=raw.splitlines()[0].removeprefix('# RIBOO v6 ')
    if not re.fullmatch(r'/[a-zA-Z0-9_./-]+',path):raise RuntimeError('Unknown project')
    base=Path(path).resolve()
    if base==ROOT or Path.home() not in base.parents or base!=Path(path):raise RuntimeError('Use a new folder')
    if prop('WorkingDirectory')!=str(OLD):raise RuntimeError('Wrong working directory')
    launcher=base/'bridge6.py'
    if launcher.is_symlink() or not launcher.is_file():raise RuntimeError('Invalid launcher')
    match=re.findall(r'^ExecStart=(/[^ ]+) -I -B -u '+re.escape(str(launcher))+r' run$',raw,re.M)
    g=re.findall(r'^Environment=CUDA_VISIBLE_DEVICES=(GPU-[a-fA-F0-9-]+)$',raw,re.M)
    if len(match)!=1 or len(g)!=1 or match[0]+' -I -B -u '+str(launcher)+' run' not in prop('ExecStart'):
        raise RuntimeError('Cannot verify prior launch settings')
    return launcher,g[0],match[0]
def reuse(base):
    for key,digest in json.loads((ROOT/'files.json').read_bytes()).items():
        if not key.startswith('Core/') or (ROOT/key).exists():continue
        src=base/key
        if not src.is_file() or src.is_symlink() or sha(src)!=digest:raise RuntimeError('Core mismatch: '+key)
        dst=ROOT/key
        dst.parent.mkdir(parents=True,exist_ok=True)
        with src.open('rb') as a,dst.open('xb') as b:shutil.copyfileobj(a,b)
def command(script,*args,env):
    subprocess.run([str(PY),'-I','-B','-u',str(ROOT/script),*args],env=env,cwd=ROOT,check=True)
def verify_disk(base):
    for rel,expected in [
        ('results/v5_binary/b68a7128c2cb_m4/best.pt','2136d73e795b3d1413886745ad003df98738121ddb8efaafb79c86193e7ef2e6'),
        ('service/v5/camera-r3/features.ts','fe54e85a8e3feea9360d105b1a45103e0863fc44eb5c5e2c9a14076fb5d3027a')]:
        p=base/rel
        if not p.is_file() or sha(p)!=expected:raise RuntimeError('Reference mismatch: '+p.name)
    print('V5 checkpoint and R3 camera hashes OK',flush=True)
def checks(launcher,gpu):
    if prop('ActiveState')!='active':raise RuntimeError('Prior worker is not active')
    verify_disk(Path.home()/'lego-ai')
    reuse(launcher.parent)
    ensure(ROOT)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
    command('test5.py',env=env)
    command('bridge5.py','verify',env=env)
    command('run5.py','check',env=env)
    command('probe5.py',env=env)
    command('verify5.py',env=env)
    print('V5 checks passed. No switch yet.',flush=True)
    return env

def demo(env):
    # A foreground session, never enable/disable services or change service configuration.
    ctl('stop',UNIT)
    try:
        if prop('ActiveState')!='inactive':raise RuntimeError('Prior worker did not stop')
        print('V5 demo starting. Wait for AWS AUTH OK. Ctrl+C when idle to restore.',flush=True)
        command('bridge5.py','run',env=env)
    finally:
        ctl('start',UNIT)
        print('Prior worker:',prop('ActiveState'),flush=True)

def stub():
    return ('# RIBOO V5 project launcher\nimport os,sys\nos.execv(sys.executable,[sys.executable,"-I","-B","-u",'+repr(str(ROOT/'bridge5.py'))+']+sys.argv[1:])\n').encode()
def replace(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)
def switch(launcher,undo=False):
    before=launcher.read_bytes()
    backup=launcher.with_name('bridge6.pre-riboo5.bak')
    if undo:
        if before!=stub() or backup.is_symlink() or sha(backup) not in KNOWN:raise RuntimeError('Unknown backup')
        target=backup.read_bytes()
    else:
        if sha(launcher) not in KNOWN:raise RuntimeError('Unknown or already patched launcher')
        if not backup.exists():
            with backup.open('xb') as f:f.write(before)
        if backup.is_symlink() or backup.read_bytes()!=before:raise RuntimeError('Backup mismatch')
        target=stub()
    if launcher.read_bytes()!=before:raise RuntimeError('Concurrent change')
    replace(launcher,target)
    try:
        ctl('restart',UNIT)
        for _ in range(6):
            time.sleep(2)
            if prop('ActiveState')!='active':raise RuntimeError('Restart failed')
    except BaseException:
        replace(launcher,before)
        ctl('restart',UNIT)
        raise
    print('Prior launcher restored' if undo else 'V5 launcher active. Verify an app request.')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['check','demo','apply','rollback','status'])
    a=ap.parse_args()
    if sys.platform!='linux' or os.getuid()==0:raise RuntimeError('Linux team account only')
    check_runtime()
    os.umask(0o077)
    info=current()
    launcher,gpu,exe=info
    system=Path(exe).resolve()==PY and not (Path(exe).parent.parent/'pyvenv.cfg').exists()
    if a.action=='status':
        print('active',prop('ActiveState')=='active','V5 launcher',launcher.read_bytes()==stub(),'system python',system)
        return
    if a.action=='rollback':return switch(launcher,True)
    if a.action=='apply' and not system:raise RuntimeError('Existing interpreter differs. Use demo. No configuration changes.')
    if sha(launcher) not in KNOWN and launcher.read_bytes()!=stub():raise RuntimeError('Unknown launcher')
    env=checks(launcher,gpu)
    if info!=current() or prop('ActiveState')!='active':raise RuntimeError('Prior settings changed')
    if a.action=='demo':demo(env)
    if a.action=='apply':switch(launcher)
if __name__=='__main__':main()
