"""Operate only the project-owned emulator and guide app. UI interaction is performed through computer use."""
from pathlib import Path
import os,subprocess,sys,time,json,re
ROOT=Path(__file__).resolve().parents[1];ADB=ROOT/'tools/android/sdk/platform-tools/adb.exe';SERIAL='emulator-5580'
env=dict(os.environ,ANDROID_USER_HOME=str(ROOT/'tools/android/android-user'),ANDROID_AVD_HOME=str(ROOT/'tools/android/avd'))
def adb(*args,raw=False):
    p=subprocess.run([str(ADB),'-s',SERIAL,*args],capture_output=True,env=env,timeout=120)
    if p.returncode:raise RuntimeError('Project emulator ADB command failed')
    return p.stdout if raw else p.stdout.decode('utf-8',errors='replace')
mode=sys.argv[1];out=ROOT/'docs/previews/guide39';out.mkdir(parents=True,exist_ok=True)
package='org.ppriboo.yaneodo.dev'
if mode=='install':
    for attempt in range(40):
        try:
            if adb('get-state').strip()=='device':break
        except RuntimeError:pass
        time.sleep(.5)
    else:raise RuntimeError('Project emulator did not reconnect after Unity build')
    print(adb('install','-r',str(ROOT/'unity/Builds/guide-v39/yaneodo-dev.apk')).strip())
    adb('reverse','tcp:8000','tcp:8039')
    adb('shell','am','force-stop',package)
    adb('shell','am','start','--user','0','-n',package+'/com.unity3d.player.UnityPlayerActivity')
    print('Started guide APK')
elif mode=='logs':
    pid=adb('shell','pidof',package).strip();assert pid.isdigit()
    log=adb('logcat','-d','--pid='+pid,'-s','Unity','AndroidRuntime')
    records=[re.split(r'GUIDE(?:30|31|32|37|38|39)_',line,1)[1] for line in log.splitlines() if re.search(r'GUIDE(?:30|31|32|37|38|39)_',line)]
    errors=sorted({kind for line in log.splitlines() for kind in ('UnityException','NullReferenceException','IndexOutOfRangeException','ArgumentException','VideoPlayer cannot','Shader error','FATAL EXCEPTION','GUIDE30_WORK_FAILED','GUIDE31_WORK_FAILED') if kind in line})
    report=dict(app_running=True,records=records,errors=errors,physical_ar_verified=False)
    (ROOT/'docs/guide39-emulator.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
