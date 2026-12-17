"""Riboo preview. Only managed files in .riboo are installed or repaired."""
from pathlib import Path
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
import msvcrt

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / '.riboo'
PY = Path(sys.executable)
ARCHIVE = 'Riboo-Team-v1.zip'
URL = 'https://github.com/pp-riboo/pp-riboo/releases/download/riboo-team-v1/' + ARCHIVE
SHA = '2b7c6c1c41418b49468bf0044174e6e534a59b1bedd81ebc3797899b158aff4b'
APP = STORE / 'team-v1'
CORE = APP / 'Core'
CSC = Path(os.environ['SystemRoot']) / 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
for key in list(os.environ):
    if key.startswith(('PIP_', 'PYTHON')) or key=='RIBOO_ENV':
        os.environ.pop(key)
os.environ.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1',
    HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
    WANDB_MODE='disabled', DO_NOT_TRACK='1', PIP_CONFIG_FILE=os.devnull,
    TORCH_HOME=str(STORE/'torch'), MPLCONFIGDIR=str(STORE/'mpl'),
    TEMP=str(STORE/'temp'), TMP=str(STORE/'temp'))
os.chdir(ROOT)

def error(code, message):
    print(f'[{code}] {message}')
    raise SystemExit(1)

def execute(args, cwd=STORE, limit=120):
    try:
        return subprocess.run(args, cwd=cwd, capture_output=True, timeout=limit)
    except subprocess.TimeoutExpired:
        error('E09','작업 시간 초과. 인터넷 상태와 실행 중인 검사 창을 확인하세요.')

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def install(*args):
    cmd=[PY,'-I','-B','-m','pip','--isolated','--disable-pip-version-check','--no-cache-dir',
         'install','--only-binary=:all:','--no-input','--timeout','100','--retries','3']
    p=execute(cmd+list(args),limit=2500)
    if p.returncode:
        why=(p.stdout+p.stderr).lower()
        if b'no space' in why or b'disk full' in why:
            error('E22','설치 공간이 부족합니다. 여유 공간을 확보하고 다시 실행하세요.')
        if b'no matching distribution' in why:
            error('E23','패키지를 찾지 못했습니다. PyPI 및 PyTorch 다운로드 사이트 연결과 Python 버전을 확인하세요.')
        if b'permission' in why or b'winerror 5' in why:
            error('E24','쓰기 권한이 없습니다. 검사 프로그램을 닫고 쓰기 가능한 폴더에서 실행하세요.')
        if b'winerror 206' in why or b'long path' in why:
            error('E25','압축을 더 짧은 경로에 풀고 다시 시도하세요.')
        error('E21','설치 실패. 인터넷, 인증서, 디스크 공간과 학교 네트워크 제한을 확인하세요.')

def cuda():
    try:
        lib=ctypes.WinDLL('nvcuda.dll')
    except OSError:
        return 'E30','NVIDIA CUDA 드라이버를 찾을 수 없습니다. 경량 검사는 가능합니다.'
    if lib.cuInit(0)!=0:
        return 'E31','CUDA 초기화 실패. NVIDIA 드라이버와 GPU 사용 가능 여부를 확인하세요.'
    count=ctypes.c_int()
    lib.cuDeviceGetCount(ctypes.byref(count))
    for i in range(count.value):
        device=ctypes.c_int()
        if lib.cuDeviceGet(ctypes.byref(device),i):continue
        major=ctypes.c_int()
        if not lib.cuDeviceGetAttribute(ctypes.byref(major),75,device) and major.value>=8:
            return '', 'CUDA 장치 감지 · BF16 하드웨어 조건 충족. 실제 계산은 설치 후 확인합니다.'
    return 'E32','BF16 하드웨어 지원 GPU가 필요합니다. 경량 검사를 선택하세요.'

def packages():
    torch='https://download.pytorch.org/whl/cu124'
    pypi='https://pypi.org/simple'
    req=CORE/'requirements.txt'
    marker=STORE/'installed.txt'
    key='cu124-2.6.0-'+digest(req)
    old=marker.exists() and marker.read_text('ascii')==key
    check=[PY,'-I','-B','-c',"import torch,torchvision,cv2,numpy,scipy,PIL,tkinter,rfdetr,safetensors,yaml;from importlib.metadata import version;assert version('rfdetr')=='1.13.2' and torch.__version__=='2.6.0+cu124' and torchvision.__version__=='0.21.0+cu124'"]
    pip_check=[PY,'-I','-m','pip','--isolated','--disable-pip-version-check','check']
    if not old or execute(check).returncode or execute(pip_check).returncode:
        if shutil.disk_usage(STORE).free<10*1024**3:
            error('E22','설치에 필요한 공간을 확보하세요. 10GB 이상 여유 공간을 권장합니다.')
        print('[3/3] CUDA용 PyTorch 설치 중 · 첫 설치에는 수 GB를 받습니다. 창을 닫지 마세요.')
        retry=['--force-reinstall'] if old else []
        install(*retry,'--index-url',torch,'torch==2.6.0+cu124','torchvision==0.21.0+cu124')
        print('추론 패키지 설치 중...')
        if retry:install(*retry,'--no-deps','--index-url',pypi,'-r',req)
        install('--index-url',pypi,'-r',req)
        result=execute(check)
        if result.returncode:
            if b'dll' in result.stderr.lower():
                error('E26','DLL 로드 실패. Microsoft Visual C++ 2015–2022 x64 런타임 및 드라이버를 확인하세요.')
            error('E27','패키지 불일치. 실행기를 새 폴더에 풀고 다시 시도하세요.')
        if execute(pip_check).returncode:
            error('E28','패키지 의존성 오류입니다. 실행기를 새 폴더에서 실행하세요.')
        marker.write_text(key,'ascii')
    else:
        print('[3/3] 전용 Python 환경 확인 완료')
    result=execute([PY,'-I','-B','-c',"""import torch,sys
if not torch.cuda.is_available():sys.exit(31)
for i in range(torch.cuda.device_count()):
    if torch.cuda.get_device_capability(i)[0]<8:continue
    with torch.cuda.device(i):
        if torch.cuda.is_bf16_supported(including_emulation=False):
            x=torch.ones((32,32),device='cuda',dtype=torch.bfloat16)
            if (x@x)[0,0].item()==32:print(i);sys.exit(0)
sys.exit(32)"""])
    if result.returncode==31:error('E31','PyTorch에서 CUDA 초기화 실패. 드라이버를 확인하세요.')
    if result.returncode==32:error('E32','BF16 연산을 지원하지 않습니다. 경량 검사를 선택하세요.')
    if result.returncode:error('E33','CUDA 연산 실패. GPU 아키텍처와 PyTorch cu124 호환성, GPU 메모리를 확인하세요.')
    return int(result.stdout.strip().splitlines()[-1])

def download(url, dest, expected):
    tmp=dest.with_suffix('.part')
    proc=execute(['curl.exe','-q','-fsSL','--proto','=https','--retry','2',
                  '--connect-timeout','20','--max-time','600','-o',tmp,url],limit=1900)
    if proc.returncode:
        error('E10','다운로드에 실패했습니다. 인터넷과 쓰기 권한, 디스크 여유 공간을 확인하세요.')
    if digest(tmp)!=expected:
        error('E11','다운로드 파일의 SHA-256이 다릅니다. 사용하지 않고 중단했습니다.')
    tmp.replace(dest)

def safe_path(root, item):
    path=root/item
    if ':' in item or not path.resolve().is_relative_to(root.resolve()) or path.resolve()!=path:
        error('E12','허용 범위 밖 경로나 연결된 파일입니다. 새 폴더에서 실행하세요.')
    return path

def restore(z, entry, path):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+'.installing')
    if tmp.is_symlink() or tmp.resolve()!=tmp:error('E12','잘못된 임시 경로입니다.')
    with z.open(entry) as src, tmp.open('wb') as dest:
        shutil.copyfileobj(src,dest)
    tmp.replace(path)

def repair():
    store=STORE/ARCHIVE
    print('[2/3] 배포 파일과 학습 가중치를 검사합니다.')
    if not store.is_file() or digest(store)!=SHA:
        previous=ROOT/ARCHIVE
        if previous.is_file() and digest(previous)==SHA:
            shutil.copyfile(previous,store)
        else:
            print('팀 통합 ZIP 다운로드 중 (314 MB)...')
            download(URL,store,SHA)
    if digest(store)!=SHA:error('E11','모델 ZIP 검증 실패')
    with zipfile.ZipFile(store) as z:
        if len(z.infolist())!=356:error('E11','ZIP 파일 목록 불일치')
        missing=damaged=0
        for item in z.infolist():
            p=safe_path(APP,item.filename)
            if p.is_file() and p.stat().st_size==item.file_size and digest(p)==hashlib.sha256(z.read(item)).hexdigest():
                continue
            if p.exists():damaged+=1
            else:missing+=1
            if 'weights/' in item.filename or p.name in ('Mask.bytes','Compare.bytes'):
                print('복구 중 ·',p.name)
            restore(z,item,p)
            if digest(p)!=hashlib.sha256(z.read(item)).hexdigest():
                error('E13','압축 해제 후 검증 실패. 디스크와 권한을 확인하세요.')
        print(f'356개 파일 확인 완료 · 누락 {missing}개 / 손상 {damaged}개 복구')
        print('주력 5개(v81 내부 DINOv2 포함) · 경량 2개 · 96단계 3D와 시점 자료 확인 완료')
    if not CSC.is_file():error('E14','Windows x64용 .NET Framework 4.8을 확인하세요.')

def lite(check):
    print('경량 모델 '+('합성 25세트 검사 중' if check else '실행 중'))
    args=['cmd.exe','/d','/c','Run-Riboo.cmd']
    if check:args.append('--audit')
    else:args.append('--desk')
    p=subprocess.run(args,cwd=APP/'Lite',stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if p.returncode:
        error('E40','경량 검사 실패. 창 중복 실행, .NET Framework 4.8 및 x64 런타임을 확인하세요.')
    if check:
        if p.stdout.count(b'Synthetic ')!=25 or b'666 steps, 2451 sites' not in p.stdout:
            error('E41','경량 모델의 단계 또는 검사 결과 수가 다릅니다.')
        print('PASS · 경량 · 666단계, 2451곳, 합성 25세트')

def adb_setup():
    sdk=shutil.which('adb.exe')
    if not sdk:
        archive=STORE/'adb.zip'
        expected='03970b47fa3fa4115287c1ed1a47226bbee4d7af467abf42b31ddcdbac02722a'
        if not archive.is_file() or digest(archive)!=expected:
            print('Android SDK Platform Tools · https://developer.android.com/tools/releases/platform-tools')
            if input('사용 조건을 확인하고 Google에서 USB 도구를 받으려면 Y 입력 > ').strip().lower()!='y':
                error('E51','ADB가 필요합니다. 휴대폰 없이 주력 사진 검사는 1번입니다.')
            download('https://dl.google.com/android/repository/platform-tools_r37.0.4-win.zip',archive,expected)
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                if not item.is_dir():
                    dest=safe_path(STORE,item.filename)
                    if not dest.exists() or digest(dest)!=hashlib.sha256(z.read(item)).hexdigest():
                        restore(z,item,dest)
        sdk=str(STORE/'platform-tools/adb.exe')
        os.environ['PATH']=str(Path(sdk).parent)+os.pathsep+os.environ['PATH']
    status=execute([sdk,'-d','get-state'],limit=25)
    if status.returncode or status.stdout.strip()!=b'device':
        if b'unauthorized' in status.stderr:error('E52','휴대폰에서 본인 PC의 USB 디버깅 요청을 승인하세요.')
        error('E53','USB 디버깅을 허용한 휴대폰 한 대만 데이터 케이블로 연결하세요.')

def core(mode):
    if mode=='usb':adb_setup()
    device=packages()
    print('PASS · CUDA BF16 행렬 연산')
    for name in ('DepthRaster','Peel35'):
        target=CORE/(name+'.exe')
        signature=STORE/(name+'.sha256')
        key=digest(CORE/(name+'.cs'))+':'
        if target.is_file() and signature.is_file() and signature.read_bytes()==(key+digest(target)).encode():
            continue
        tmp=STORE/'temp'/(name+'.exe')
        p=execute([CSC,'/nologo','/optimize+','/debug-','/out:'+str(tmp),name+'.cs'],cwd=CORE)
        if p.returncode:error('E42','3D 도우미 빌드 실패. 다른 검사 창을 닫고 .NET 및 쓰기 권한을 확인하세요.')
        tmp.replace(target)
        signature.write_bytes((key+digest(target)).encode())
    # Select the GPU in the worker as well as the preflight. Never report device identifiers.
    code="""import sys,runpy,torch
torch.cuda.set_device(int(sys.argv[1]))
sys.path.insert(0,'.')
sys.argv=sys.argv[2:]
runpy.run_path(sys.argv[0],run_name='__main__')"""
    action={'core':['desk.py'],'usb':['usb.py','usb'],'check':['check.py'],'all':['check.py'],'ui-test':['desk.py','--test']}[mode]
    print('주력 모델 실행 중 ...')
    p=subprocess.run([PY,'-I','-B','-u','-X','utf8','-c',code,str(device),*action],
                     cwd=CORE,stderr=subprocess.PIPE)
    if p.returncode:
        msg=p.stderr.lower()
        if b'out of memory' in msg:error('E34','GPU 메모리 부족. 다른 GPU 작업을 닫고 다시 실행하세요.')
        if b'no kernel image' in msg:error('E33','그래픽카드와 CUDA 12.4 패키지가 호환되지 않습니다.')
        if b'filenotfound' in msg:error('E43','필요한 파일이 없어 중단했습니다. 실행기를 다시 시작하세요.')
        if mode=='usb':error('E54','USB 전달 또는 검사 시작 실패. 기기 승인, 포트 47181 중복을 확인하세요.')
        error('E44','주력 모델 실행 또는 검사 실패. GPU 드라이버와 메모리, 설치 상태를 확인하세요.')
    if mode in ('check','all'):print('PASS · 주력 · 다른 각도 요청 → 87087 T032 경고 → 재검사 해제')

def main():
    if STORE.resolve()!=STORE or APP.resolve()!=APP:error('E12','전용 폴더의 연결 상태를 확인하세요.')
    (STORE/'temp').mkdir(exist_ok=True)
    with (STORE/'running.lock').open('a+b') as lock:
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:error('E08','실행 중인 다른 리부 창을 닫아 주세요.')
        print('리부  |  팀 통합 실행기     31146')
        code,reason=cuda()
        print('[1/3]',code,reason)
        choices={'1':'core','2':'lite','3':'usb','4':'all','5':'files','6':'lite-check'}
        if len(sys.argv)==1:
            print('\n1  주력 모델로 사진 검사    2  경량 모델로 사진 검사\n3  USB 연결 검사           4  두 모델 자동 점검\n5  파일 확인 및 복구       6  경량 모델 자동 점검\n0  종료')
            pick=input('번호 선택 > ').strip()
            if pick=='0':return
            mode=choices.get(pick)
        else:mode=sys.argv[1]
        if mode not in (*choices.values(),'check','ui-test'):error('E04','메뉴에서 실행할 번호를 선택하세요.')
        if code and mode in ('core','usb','check','ui-test'):error(code,reason)
        repair()
        if mode in ('lite','lite-check','all'):lite(mode!='lite')
        if mode in ('core','usb','check','all','ui-test'):
            if code:error(code,'경량 점검 완료. 주력 검사는 GPU 조건을 충족하지 않아 건너뛰었습니다.')
            core(mode)

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:sys.exit(130)
    except PermissionError:error('E24','권한 또는 파일 잠금 문제입니다. 실행 중인 검사 창을 닫고 다시 실행하세요.')
    except zipfile.BadZipFile:error('E11','압축 파일을 읽을 수 없습니다.')
    except OSError as e:error('E05','파일 또는 프로그램 접근 실패. Windows 오류 번호 '+str(getattr(e,'winerror',None)))
    except Exception as e:error('E99','초기화 실패 · '+type(e).__name__)
