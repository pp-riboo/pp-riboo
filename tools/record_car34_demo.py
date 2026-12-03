"""Record only the project-owned Android emulator, with an edit audit trail."""
from pathlib import Path
import subprocess,os,time,json,re,sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'tmp/car34-demo';OUT.mkdir(parents=True,exist_ok=True)
ADB=ROOT/'tools/android/sdk/platform-tools/adb.exe';SERIAL='emulator-5580'
ENV=dict(os.environ,ANDROID_USER_HOME=str(ROOT/'tools/android/android-user'),ANDROID_AVD_HOME=str(ROOT/'tools/android/avd'))
PACKAGE='org.ppriboo.yaneodo.dev'
def adb(*args,check=True):
 p=subprocess.run([str(ADB),'-s',SERIAL,*args],capture_output=True,env=ENV,timeout=40,creationflags=subprocess.CREATE_NO_WINDOW)
 if check and p.returncode:raise RuntimeError('Project emulator command failed')
 return p.stdout
def tap(x,y):adb('shell','input','tap',str(round(x*1080/390)),str(round(y*1080/390)))
def shot(name): (OUT/(name+'.png')).write_bytes(adb('exec-out','screencap','-p'))
def logs(name):
 pid=adb('shell','pidof',PACKAGE).decode().strip();assert pid.isdigit()
 text=adb('logcat','-d','--pid='+pid,'-s','Unity','AndroidRuntime').decode(errors='replace')
 records=[re.split(r'GUIDE(?:30|31|32)_',line,1)[1] for line in text.splitlines() if re.search(r'GUIDE(?:30|31|32)_',line)]
 errors=sorted({kind for line in text.splitlines() for kind in ('UnityException','NullReferenceException','IndexOutOfRangeException','ArgumentException','FATAL EXCEPTION','WORK_FAILED') if kind in line})
 (OUT/(name+'-log.json')).write_text(json.dumps(dict(records=records,errors=errors),indent=2),encoding='utf-8')
def record(name,actions):
 assert not adb('shell','pidof','screenrecord',check=False).strip(),'Another recording is active'
 remote='/sdcard/yaneodo-car-demo-'+name+'.mp4'
 p=subprocess.Popen([str(ADB),'-s',SERIAL,'shell','screenrecord','--size','720x1280','--bit-rate','6000000','--time-limit','120',remote],env=ENV,stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
 start=time.monotonic();time.sleep(1)
 pid=adb('shell','pidof','screenrecord').decode().strip();assert pid.isdigit()
 events=[]
 try:
  for action in actions:
   if len(action)==1:time.sleep(action[0])
   else:
    x,y,delay,label=action;events.append(dict(seconds=round(time.monotonic()-start,3),x=x,y=y,label=label));tap(x,y);time.sleep(delay)
  shot(name)
 finally:
  adb('shell','kill','-2',pid,check=False)
  p.communicate(timeout=30)
 adb('pull',remote,str(OUT/(name+'.mp4')))
 logs(name)
 (OUT/(name+'-events.json')).write_text(json.dumps(dict(scene=name,events=events,source='direct_android_screenrecord',synthetic_input_real_neural_model=name!='07-real-photo',input_origin='public_real_lego_reference' if name=='07-real-photo' else 'development_synthetic'),indent=2),encoding='utf-8')
 print('Recorded',name,flush=True)

mode=sys.argv[1]
if mode=='reset':
 adb('reverse','tcp:8000','tcp:8034');adb('shell','am','force-stop',PACKAGE);adb('shell','am','start','--user','0','-n',PACKAGE+'/com.unity3d.player.UnityPlayerActivity');time.sleep(8);shot('ready');print('App restarted')
elif mode=='intro':record('01-guide',[(2,),(195,640,3,'open_car_guide'),(275,455,2,'on_demand_mode'),(195,580,3,'start_synthetic_neural_trial')])
elif mode=='normal':record('02-normal',[(2,),(100,537,4,'assembly_3d'),(34,38,2,'guide'),(195,640,2,'capture'),(195,640,4,'infer_normal'),(195,640,3,'advance_to_step_2')])
elif mode=='jump-last':
 tap(280,537);time.sleep(1)
 for _ in range(4):adb('shell','input','swipe','540','1300','540','440','450');time.sleep(.7)
 shot('last-step-list');print('Scrolled step list')
elif mode=='missing':record('03-missing',[(2,),(195,255,2,'choose_step_18'),(195,640,2,'capture'),(195,178,2,'select_synthetic_missing'),(195,640,4,'infer_missing'),(195,640,5,'bumper_correction_3d'),(75,485,3,'rotate'),(195,485,3,'replay'),(315,485,7,'repair_video')])
elif mode=='ar':record('04-ar',[(195,640,2,'return_to_3d'),(195,585,3,'ar_instructions'),(195,640,23,'try_actual_ar_camera_and_tracking'),(4,)])
elif mode=='recheck':record('05-recheck',[(34,38,2,'back_to_3d'),(195,640,2,'new_capture'),(195,640,4,'infer_repaired_input'),(195,640,3,'advance_to_step_19')])
elif mode=='other':record('06-other-missing',[(2,),(195,462,2,'choose_step_21'),(195,640,2,'capture'),(195,218,2,'other_part_missing_synthetic'),(195,640,5,'infer_other_missing'),(195,585,5,'normal_assembly_3d_without_guessed_part')])
elif mode=='real':record('07-real-photo',[(2,),(80,270,5,'select_public_real_lego_photo'),(195,640,7,'infer_real_photo_without_label')])
elif mode=='capture':shot(sys.argv[2]);print('Captured')
