"""Project-only emulator diagnostics; no physical devices or general PC files."""
from pathlib import Path
import os,subprocess,sys,time,json
ROOT=Path(__file__).resolve().parents[1];ADB=ROOT/'tools/android/sdk/platform-tools/adb.exe';SERIAL='emulator-5580'
env=dict(os.environ,ANDROID_USER_HOME=str(ROOT/'tools/android/android-user'),ANDROID_AVD_HOME=str(ROOT/'tools/android/avd'))
sys.excepthook=lambda t,v,b:print('Emulator check failed:',t.__name__)
def adb(*args,raw=False):
    p=subprocess.run([str(ADB),'-s',SERIAL,*args],capture_output=True,env=env,timeout=90)
    if p.returncode:raise RuntimeError('ADB command failed')
    return p.stdout if raw else p.stdout.decode('utf-8',errors='replace')
for attempt in range(20):
    try:
        if adb('get-state').strip()=='device':break
    except RuntimeError:pass
    time.sleep(.5)
else:raise RuntimeError('Project emulator not connected')
mode=sys.argv[1];out=ROOT/'docs/previews/v28';out.mkdir(parents=True,exist_ok=True)
if mode=='install':
    print(adb('install','-r',str(ROOT/'unity/Builds/emulator-v28-fixed/yaneodo-dev.apk')).strip())
    adb('reverse','tcp:8000','tcp:8028');print(adb('shell','am','start','--user','0','-n','org.ppriboo.yaneodo.dev/com.unity3d.player.UnityPlayerActivity').strip())
elif mode=='capture':
    name=sys.argv[2];assert name.replace('-','').isalnum()
    time.sleep(2)  # Allow the software-rendered ARM translation frame to settle.
    (out/(name+'.png')).write_bytes(adb('exec-out','screencap','-p',raw=True));print('Saved Android-only',name)
elif mode=='tap':
    x,y=map(int,sys.argv[2:4]);assert 0<=x<1080 and 0<=y<1920
    adb('shell','input','tap',str(x),str(y));print('Tapped observed Android UI')
elif mode=='swipe':
    values=list(map(int,sys.argv[2:6]));assert all(0<=v<1920 for v in values)
    adb('shell','input','swipe',*[str(v) for v in values],'500');print('Swiped observed Android UI')
elif mode=='set-server-field':
    # Call only after observing focus in the API URL field of this test app.
    adb('shell','input','keyevent','123');adb('shell','input','keyevent',*(['67']*21))
    adb('shell','input','text','http://10.0.2.2:8028');print('Entered emulator host alias in focused URL field')
elif mode=='logs':
    pid=adb('shell','pidof','org.ppriboo.yaneodo.dev').strip();assert pid.isdigit()
    log=adb('logcat','-d','--pid='+pid,'-s','Unity','AndroidRuntime');lines=[]
    for line in log.splitlines():
        if 'YANEODO_EMULATOR_INFERENCE' in line:lines.append(line.split('YANEODO_EMULATOR_INFERENCE ',1)[1])
    report={'project_app_running':True,'inference_log_lines':lines,'capsule_collider_error':'CapsuleCollider' in log and "doesn't exist" in log,
            'fatal_exception':'FATAL EXCEPTION' in log,'physical_device':False}
    (ROOT/'research/pair_local_v28/results/emulator-log-check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='inference_log_lines'}));print('Inference records',len(lines))
