"""Project-local Unity batch build, preserving all previous APKs."""
from pathlib import Path
import os,json,subprocess,time,sys,hashlib
root=Path(__file__).resolve().parents[1];editor=Path('Unity.exe')
sys.excepthook=lambda t,v,b:print('v29 build failed:',t.__name__)
tool=json.loads((root/'tools/android/toolchain.json').read_text());out=root/'unity/Builds/emulator-v29';log=root/'tmp/v29-unity-build.log';tmp=root/'tmp/android-build';tmp.mkdir(exist_ok=True);out.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,JAVA_HOME=tool['jdk'],ANDROID_SDK_ROOT=tool['sdk'],ANDROID_NDK_ROOT=tool['ndk'],GRADLE_USER_HOME=str(root/'tools/android/gradle-cache'),ANDROID_USER_HOME=str(root/'tools/android/android-user'),YANEODO_BUILD_OUTPUT=str(out),TEMP=str(tmp),TMP=str(tmp))
start=time.monotonic();p=subprocess.run([str(editor),'-batchmode','-nographics','-quit','-projectPath',str(root/'unity'),'-executeMethod','Yaneodo.Editor.BuildTools.BuildEmulator','-buildTarget','Android','-logFile',str(log)],env=env,cwd=root/'unity',creationflags=subprocess.CREATE_NO_WINDOW)
apk=out/'yaneodo-dev.apk';record=dict(exit_code=p.returncode,seconds=round(time.monotonic()-start,2),apk_exists=apk.exists())
if apk.exists():record.update(apk=apk.relative_to(root).as_posix(),bytes=apk.stat().st_size,sha256=hashlib.sha256(apk.read_bytes()).hexdigest())
if log.exists():
    text=log.read_text(encoding='utf-8',errors='replace');record.update(license_error=any(x in text for x in ['No valid Unity Editor license','0 matching entitlements']),compiler_error='error CS' in text)
(root/'research/multiview_v29/results/build.json').write_text(json.dumps(record,indent=2),encoding='utf-8');print(json.dumps(record));sys.exit(p.returncode)
