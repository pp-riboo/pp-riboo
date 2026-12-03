"""Operate only the project-owned emulator and guide app. Coordinates are 390-wide UI units."""
from pathlib import Path
import os,subprocess,sys,time,json,re
ROOT=Path(__file__).resolve().parents[1];ADB=ROOT/'tools/android/sdk/platform-tools/adb.exe';SERIAL='emulator-5580'
env=dict(os.environ,ANDROID_USER_HOME=str(ROOT/'tools/android/android-user'),ANDROID_AVD_HOME=str(ROOT/'tools/android/avd'))
def adb(*args,raw=False):
    p=subprocess.run([str(ADB),'-s',SERIAL,*args],capture_output=True,env=env,timeout=120)
    if p.returncode:raise RuntimeError('Project emulator ADB command failed')
    return p.stdout if raw else p.stdout.decode('utf-8',errors='replace')
mode=sys.argv[1];out=ROOT/'docs/previews/guide37';out.mkdir(parents=True,exist_ok=True)
package='org.ppriboo.yaneodo.dev'
if mode=='install':
    for attempt in range(40):
        try:
            if adb('get-state').strip()=='device':break
        except RuntimeError:pass
        time.sleep(.5)
    else:raise RuntimeError('Project emulator did not reconnect after Unity build')
    print(adb('install','-r',str(ROOT/'unity/Builds/guide-v37/yaneodo-dev.apk')).strip())
    adb('reverse','tcp:8000','tcp:8034')
    adb('shell','am','force-stop',package)
    adb('shell','am','start','--user','0','-n',package+'/com.unity3d.player.UnityPlayerActivity')
    print('Started guide APK')
elif mode=='capture':
    name=sys.argv[2];assert name.replace('-','').isalnum();time.sleep(1)
    (out/(name+'.png')).write_bytes(adb('exec-out','screencap','-p',raw=True));print('Saved',name)
elif mode in ('tap','sequence'):
    points=list(map(float,sys.argv[2:]));assert len(points)%2==0
    with __import__('PIL.Image',fromlist=['Image']).open(__import__('io').BytesIO(adb('exec-out','screencap','-p',raw=True))) as screenshot: width,height=screenshot.size
    for x,y in zip(points[::2],points[1::2]):
        assert 0<=x<390 and 0<=y<694
        adb('shell','input','tap',str(round(x*width/390)),str(round(y*width/390)))
        time.sleep(1.3)
    print('Tapped guide UI',len(points)//2,'times')
elif mode=='server':
    adb('shell','input','keyevent','123');adb('shell','input','keyevent',*(['67']*50))
    adb('shell','input','text','http://127.0.0.1:8000');print('Entered local guide server URL')
elif mode=='back':
    adb('shell','input','keyevent','4');time.sleep(1);print('Returned within project emulator')
elif mode=='logs':
    pid=adb('shell','pidof',package).strip();assert pid.isdigit()
    log=adb('logcat','-d','--pid='+pid,'-s','Unity','AndroidRuntime')
    records=[re.split(r'GUIDE(?:30|31|32|37)_',line,1)[1] for line in log.splitlines() if re.search(r'GUIDE(?:30|31|32|37)_',line)]
    errors=sorted({kind for line in log.splitlines() for kind in ('UnityException','NullReferenceException','IndexOutOfRangeException','ArgumentException','VideoPlayer cannot','Shader error','FATAL EXCEPTION','GUIDE30_WORK_FAILED','GUIDE31_WORK_FAILED') if kind in line})
    report=dict(app_running=True,records=records,errors=errors,physical_ar_verified=False)
    (ROOT/'docs/guide37-emulator.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
