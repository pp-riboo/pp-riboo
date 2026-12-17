"""Use an isolated snapshot of only the Unity sources. Never modify the existing preview checkout."""
from pathlib import Path
import os,sys,subprocess,time,shutil,hashlib,json,re
A=Path(__file__).resolve().parent
W=A.parents[1]; SRC=W.parent/'riboo-release31146'/'unity'
DEST=W/'tmp/u81'; KIT=W/'tools/android'; TEMP=DEST/'buildtmp'
U=Path('TOOLS/UnityEditor')
OUT=DEST/'Builds/guide-preview'
def check():
    assert W.name=='yaneodo' and DEST.resolve()==DEST and DEST.is_relative_to(W/'tmp') and SRC.resolve()==SRC
def init():
    check()
    if DEST.exists():
        assert (DEST/'.lab81').exists()
        return
    dirs=['Assets','Packages','ProjectSettings']
    for d in dirs:
        top=SRC/d
        assert top.is_dir() and top==top.resolve() and all(p.resolve()==p for p in top.rglob('*'))
    DEST.mkdir(exist_ok=False)
    for d in dirs:shutil.copytree(SRC/d,DEST/d)
    (DEST/'.lab81').write_text('Isolated preview build. No checkout or signing material.\n','utf8')
    print('snapshot ready',len(list((DEST/'Assets').rglob('*.cs'))),'C# files',flush=True)
def env():
    check()
    TEMP.mkdir(exist_ok=True,parents=True)
    config=json.loads((KIT/'toolchain.json').read_text('utf-8-sig'))
    out=dict(os.environ,JAVA_HOME=config['jdk'],ANDROID_SDK_ROOT=config['sdk'],ANDROID_NDK_ROOT=config['ndk'],GRADLE_USER_HOME=str(KIT/'gradle-cache'),ANDROID_USER_HOME=str(KIT/'android-user'),YANEODO_BUILD_OUTPUT=str(OUT),TMP=str(TEMP),TEMP=str(TEMP),UNITY_DISABLE_TELEMETRY='1',UNITY_THISISABUILDMACHINE='1')
    return out
def run(mode):
    check();assert U.exists()and (DEST/'.lab81').is_file()
    method={'init':'BuildTools.CreateProject','build':'BuildTools.BuildAndroid','qa':'LabChecks81.Run'}[mode]
    args=[str(U),'-batchmode','-quit','-projectPath',str(DEST),'-buildTarget','Android','-executeMethod','Yaneodo.Editor.'+method,'-logFile','-']
    if mode!='visual':args.append('-nographics')
    start=time.time()
    p=subprocess.Popen(args,env=env(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=DEST,creationflags=subprocess.CREATE_NO_WINDOW)
    print('Unity 6000.3.18f1',mode,flush=True)
    recent=[];logged=0
    for raw in p.stdout:
        line=raw.decode('utf8','replace').strip()
        if not line:continue
        if re.search('(?i)error|fail|compil|YANEODO_|LAB81|succeed|Android Gradle|Preparing|^Building|licens|Aborting|[Tt]otal build',line)and not re.search('(?i)user|token|secret|serial|signature|hashed|machine|tracked|email|licensing::|id:|https?://|auth|session|key|JDK=|assembly reference',line):
            line=re.sub(r'([a-zA-Z]:[\\/])\S*','[build]',line)
            if len(line)>190 or '@' in line:continue
            if re.search('(?i)error CS|no valid|YANEODO_|LAB81|Aborting|build succeeded|BUILD FAILED',line)and logged<23:
                print(line,flush=True);logged+=1
            recent.append(line)
    result=p.wait()
    print('result',result,'time',round(time.time()-start),'s',flush=True)
    if result:
        for line in recent[-10:]:print(line[:190])
        raise SystemExit(result)
    if mode=='build':
        apk=OUT/'yaneodo-dev.apk';assert apk.is_file()and apk.stat().st_mtime>=start-2
        print('apk_bytes',apk.stat().st_size)
if __name__=='__main__':
    init()
    if sys.argv[1]!='copy':run(sys.argv[1])
