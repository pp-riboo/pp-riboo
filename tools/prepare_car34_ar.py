"""Configure only this project's emulator; never access a personal Android device."""
from pathlib import Path
import os,subprocess,time,sys,json
ROOT=Path(__file__).resolve().parents[1];SDK=ROOT/'tools/android/sdk';ADB=SDK/'platform-tools/adb.exe';AVD='yaneodo_v28_api35'
env=dict(os.environ,ANDROID_USER_HOME=str(ROOT/'tools/android/android-user'),ANDROID_AVD_HOME=str(ROOT/'tools/android/avd'),ANDROID_SDK_ROOT=str(SDK))
def adb(*a):return subprocess.run([str(ADB),'-s','emulator-5580',*a],capture_output=True,env=env,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW).stdout.decode(errors='replace')
assert AVD in adb('emu','avd','name'),'Refuse to operate another emulator'
config=ROOT/f'tools/android/avd/{AVD}.avd/config.ini';original=config.read_text();backup=ROOT/'tmp/car34-avd-original.ini'
if not backup.exists():backup.write_text(original)
adb('emu','kill');time.sleep(4)
updated=original.replace('hw.camera.back=emulated','hw.camera.back=virtualscene').replace('hw.gpu.enabled=no','hw.gpu.enabled=yes')
config.write_text(updated)
args=[str(SDK/'emulator/emulator.exe'),'-avd',AVD,'-port','5580','-no-window','-no-audio','-no-snapshot','-gpu',('host' if '--host-gpu' in sys.argv else 'swiftshader'),'-camera-back','virtualscene']
with (ROOT/'tmp/car34-emulator.log').open('wb') as log:
    p=subprocess.Popen(args,env=env,cwd=ROOT,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
(ROOT/'docs/car34-ar-environment.json').write_text(json.dumps(dict(emulator='project emulator-5580',camera='virtualscene',gpu=('host' if '--host-gpu' in sys.argv else 'swiftshader'),system_abi='x86_64',unity_app_abi='arm64-v8a',arcore='1.56.0 official emulator APK, SHA256 verified',tracking_verified=False),indent=2))
print('Project virtual-scene emulator starting; PID',p.pid)
