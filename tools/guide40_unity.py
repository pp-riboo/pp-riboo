"""Build/render only this guide project; preserve v30 APK and reports."""
from pathlib import Path
import os,json,subprocess,time,sys,hashlib
root=Path(__file__).resolve().parents[1];mode=sys.argv[1];assert mode in ('preview','render','refine','build','motion','truck','photo','dataset','smoke','repair')
editor=Path('Unity.exe');tool=json.loads((root/'tools/android/toolchain.json').read_text());out=root/'unity/Builds/guide-v40';out.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,JAVA_HOME=tool['jdk'],ANDROID_SDK_ROOT=tool['sdk'],ANDROID_NDK_ROOT=tool['ndk'],GRADLE_USER_HOME=str(root/'tools/android/gradle-cache'),ANDROID_USER_HOME=str(root/'tools/android/android-user'),YANEODO_BUILD_OUTPUT=str(out),TEMP=str(root/'tmp/android-build'),TMP=str(root/'tmp/android-build'))
method={'repair':'Yaneodo.Editor.GuideRepair40.Run','smoke':'Yaneodo.Editor.GuideSmoke40.Run','dataset':'Yaneodo.Editor.GuideRender40.Run','photo':'Yaneodo.Editor.PhotoOverlaySmoke38.Run','truck':'Yaneodo.Editor.Truck31146Render.Render','motion':'Yaneodo.Editor.CarMotion33.Render','refine':'Yaneodo.Editor.GuideRender32.Refine','preview':'Yaneodo.Editor.GuideRender32.Preview','render':'Yaneodo.Editor.CarRender37.Render','build':'Yaneodo.Editor.BuildTools.BuildEmulator'}[mode];log=root/f'tmp/guide40-{mode}.log';args=[str(editor),'-batchmode','-quit','-projectPath',str(root/'unity'),'-executeMethod',method,'-logFile',str(log)]
if mode=='build':args+=['-nographics','-buildTarget','Android']
start=time.monotonic();p=subprocess.run(args,env=env,cwd=root/'unity',creationflags=subprocess.CREATE_NO_WINDOW);report=dict(mode=mode,exit_code=p.returncode,seconds=round(time.monotonic()-start,2));apk=out/'yaneodo-dev.apk'
if mode=='build' and apk.exists():report.update(apk=apk.relative_to(root).as_posix(),bytes=apk.stat().st_size,sha256=hashlib.sha256(apk.read_bytes()).hexdigest())
(root/f'docs/guide40-{mode}.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report));sys.exit(p.returncode)
