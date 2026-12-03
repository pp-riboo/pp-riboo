"""Only the project-owned emulator-5580, APK and Android screenshots."""
from pathlib import Path
import os,subprocess,sys,time,json
ROOT=Path(__file__).resolve().parents[1];ADB=ROOT/'tools/android/sdk/platform-tools/adb.exe';SERIAL='emulator-5580'
env=dict(os.environ,ANDROID_USER_HOME=str(ROOT/'tools/android/android-user'),ANDROID_AVD_HOME=str(ROOT/'tools/android/avd'))
sys.excepthook=lambda t,v,b:print('Emulator v29 check failed:',t.__name__)
def adb(*args,raw=False):
    p=subprocess.run([str(ADB),'-s',SERIAL,*args],capture_output=True,env=env,timeout=120)
    if p.returncode:raise RuntimeError('ADB command failed')
    return p.stdout if raw else p.stdout.decode('utf-8',errors='replace')
for _ in range(30):
    try:
        if adb('get-state').strip()=='device':break
    except RuntimeError:pass
    time.sleep(.5)
else:raise RuntimeError('Project emulator not connected')
mode=sys.argv[1];out=ROOT/'docs/previews/v29';out.mkdir(parents=True,exist_ok=True)
if mode=='install':
    print(adb('install','-r',str(ROOT/'unity/Builds/emulator-v29/yaneodo-dev.apk')).strip());adb('reverse','tcp:8000','tcp:8029')
    adb('shell','am','force-stop','org.ppriboo.yaneodo.dev');print(adb('shell','am','start','--user','0','-n','org.ppriboo.yaneodo.dev/com.unity3d.player.UnityPlayerActivity').strip())
elif mode=='capture':
    name=sys.argv[2];assert name.replace('-','').isalnum();time.sleep(2);(out/(name+'.png')).write_bytes(adb('exec-out','screencap','-p',raw=True));print('Saved Android screenshot',name)
elif mode=='tap':
    x,y=map(int,sys.argv[2:4]);assert 0<=x<1080 and 0<=y<1920;adb('shell','input','tap',str(x),str(y));print('Tapped Android UI')
elif mode=='swipe':
    v=list(map(int,sys.argv[2:6]));assert all(0<=n<1920 for n in v);adb('shell','input','swipe',*[str(n) for n in v],'500');print('Swiped Android UI')
elif mode=='set-server-field':
    adb('shell','input','keyevent','123');adb('shell','input','keyevent',*(['67']*21));adb('shell','input','text','http://10.0.2.2:8029');print('Entered emulator host URL in focused field')
elif mode=='logs':
    pid=adb('shell','pidof','org.ppriboo.yaneodo.dev').strip();assert pid.isdigit();log=adb('logcat','-d','--pid='+pid,'-s','Unity','AndroidRuntime');lines=[]
    for line in log.splitlines():
        if 'YANEODO_EMULATOR_V29' in line:lines.append(line.split('YANEODO_EMULATOR_V29 ',1)[1])
    report=dict(project_app_running=True,inference_log_lines=lines,capsule_collider_error='CapsuleCollider' in log and "doesn't exist" in log,fatal_exception='FATAL EXCEPTION' in log,physical_device=False)
    (ROOT/'research/multiview_v29/results/emulator-log-check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print('Inference records',len(lines),'Fatal',report['fatal_exception'])
