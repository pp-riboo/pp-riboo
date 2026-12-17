"""Build the same portable code for host cross-checks and two Android 64-bit ABIs."""
import os,sys,subprocess,ctypes as ct,re,hashlib,json,time
from pathlib import Path
import numpy as np,cv2
A=Path(__file__).resolve().parent
W=A.parents[1]
CPP=A/'native84'
BASE=A/'private/v84'
BIN=W/'tools/android/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/windows-x86_64/bin'
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(argv,root):
    assert root.resolve()==root and root.is_relative_to(BASE)
    opts=dict(os.environ,TEMP=str(root),TMP=str(root),TMPDIR=str(root))
    proc=subprocess.run([str(a)for a in argv],cwd=root,capture_output=True,env=opts)
    if proc.returncode:
        msg=(proc.stdout+proc.stderr).decode('utf8','replace').replace(str(A),'src').replace(str(BIN),'ndk')
        raise RuntimeError(msg[:980])
def build84(source='core84',platform='host'):
    assert re.fullmatch('[a-z]+8[4-9]',source)
    assert platform in ('host','arm64-v8a','x86_64')
    entry=CPP/(source+'.cpp')
    keys=sorted(CPP.glob('*.cpp'))
    ident=hashlib.sha256(b' '.join(p.read_bytes()for p in [*keys,Path(__file__)])).hexdigest()[:14]
    assert entry in keys and entry.resolve()==entry
    dest=BASE/'compile'/platform/(source+'-'+ident)
    dest.mkdir(parents=True,exist_ok=True);assert dest.resolve()==dest
    core=dest/('riboo84.dll'if platform=='host'else'libriboo84.so')
    if not core.exists():
        clang=BIN/'clang++.exe';assert clang.exists()and clang.resolve()==clang
        flags=[clang,'-fno-ident','-std=c++17','-O3','-ffast-math','-fno-exceptions','-fno-rtti','-fno-builtin','-ffile-prefix-map='+str(A)+'=.',entry]
        if platform=='host':
            run([*flags,'-target','x86_64-pc-windows-msvc','-fno-stack-protector','-c','-o','out.obj'],dest)
            run([BIN/'ld.lld.exe','-flavor','link','/dll','/noentry','/nodefaultlib','/release','/timestamp:0','/out:'+core.name,'out.obj'],dest)
        else:
            target='aarch64'if platform=='arm64-v8a'else'x86_64'
            run([*flags,'--target='+target+'-linux-android26','-fPIC','-fvisibility=hidden','-shared','-nostdlib++','-Wl,-soname,libriboo84.so,-z,max-page-size=16384,-z,relro,-z,now,--build-id=none','-s','-o',core.name],dest)
    assert core.is_file()and core.resolve()==core
    return core
ptr=ct.c_void_p;integer=ct.c_int
def address(a):
    assert a.flags.c_contiguous
    return a.ctypes.data_as(ptr)
class Native84:
    def __init__(self,source='core84'):
        self.dll=ct.CDLL(str(build84(source)))
        self.mem=np.empty(400000,'f')
        self.weight=np.frombuffer((BASE/'android/Mask84.bytes').read_bytes(),'u1')
        self.dll.mask84.argtypes=[ptr,integer]*4
        self.dll.mask84.restype=integer
    def mask(self,rgb):
        assert rgb.dtype==np.uint8 and rgb.shape==(128,128,3)
        src=np.ascontiguousarray(rgb)
        out=np.empty((128,128),'f')
        rc=self.dll.mask84(address(self.weight),len(self.weight),address(src),src.size,address(self.mem),self.mem.size,address(out),out.size)
        assert rc==0 and np.isfinite(out).all()
        return out
def verify84():
    from mobile84 import chosen84,bank84,torch,init82
    init82();model=chosen84()
    native=Native84()
    examples=np.stack([q for i,q in enumerate(bank84('public','dev'))if i%13==0])[:,:,:,:3].copy()
    x=torch.from_numpy(examples).permute(0,3,1,2).float()/255.
    with torch.no_grad():pred=model(x).sigmoid()[:,0].numpy()
    start=time.perf_counter();result=np.stack([native.mask(q)for q in examples])
    elapsed=(time.perf_counter()-start)*1000/len(result)
    diff=np.abs(result-pred)
    print('CPU mask parity',len(result),round(elapsed,1),'ms',float(diff.max()),float(diff.mean()))
    assert diff.max()<.0001
if __name__=='__main__':
    for a in sys.argv[1:]:
        if a=='verify':verify84()
        else:
            for target in ('host','arm64-v8a','x86_64'):
                file=build84(a,target);print(a,target,file.stat().st_size,filehash(file)[:12])
