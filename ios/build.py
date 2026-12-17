"""Create a separate RIBOO v101 iPhone project. No credentials or uploads."""
import argparse, os, re, shutil, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
UNITY=ROOT/'unity'
VERSION='6000.3.18f1'

def flatten(name,seen):
    if not re.fullmatch('[a-z0-9]+[.]cpp',name) or name in seen:
        raise ValueError('Unexpected native source '+name)
    seen.add(name)
    return re.sub(r'^#include "([^"]+)"\s*$',lambda m:flatten(m[1],seen)+'\n',
                  (ROOT/'native88'/name).read_text(encoding='utf8'),flags=re.M)

def prepare(out):
    dst=out/'Unity-iOS'
    for item in ['Assets','Packages','ProjectSettings']:
        def ignore(folder,names):
            if Path(folder)==UNITY/'Assets/Yaneodo':return {'Editor','Editor.meta'}
            if Path(folder)==UNITY/'Assets/Plugins':return {'Android','Android.meta','x86_64','x86_64.meta'}
            return {'.DS_Store'}
        shutil.copytree(UNITY/item,dst/item,ignore=ignore)
    assets=dst/'Assets'
    plug=assets/'Plugins/iOS'
    plug.mkdir(parents=True,exist_ok=True)
    native=flatten('final86.cpp',set())
    rt=assets/'Yaneodo/Runtime'
    for sym in re.findall(r'static extern int (\w+)\(', (rt/'PhoneModel86.cs').read_text(encoding='utf8')):
        if not re.search(r'\b'+sym+r'\s*\(',native):raise ValueError('Missing native '+sym)
    (plug/'Riboo86.cpp').write_text(native,encoding='utf8')
    shutil.copyfile(HERE/'Riboo98.mm',plug/'Riboo98.mm')
    shutil.copyfile(HERE/'Bridge98.cs',rt/'Bridge98.cs')
    (assets/'Editor').mkdir(exist_ok=True)
    shutil.copyfile(HERE/'Export98.cs',assets/'Editor/Export98.cs')
    def patch(name,a,b):
        f=rt/name
        text=f.read_text(encoding='utf8')
        if text.count(a)!=1:raise ValueError('Review '+name)
        f.write_text(text.replace(a,b),encoding='utf8')
    patch('PhoneModel86.cs','Lib="riboo84"','Lib="__Internal"')
    patch('CloudInspection96.cs','if(op=="clear"){session98=device96="";}',
          'if(op=="clear"){session98=device96="";}\n#if UNITY_IOS && !UNITY_EDITOR\n            AppleKey98(op);\n#endif')
    patch('TruckPartManual.cs','#else\n            manualMessage = "원본 PDF',
          '#elif UNITY_IOS && !UNITY_EDITOR\n            if(generation==manualGeneration)ApplePage98(number);\n            if(truckPageImage==null)manualMessage="설명서 페이지를 열 수 없어요.";\n            yield break;\n#else\n            manualMessage = "원본 PDF')
    patch('MemoryPicker81.cs','using System;\nusing UnityEngine;',
          'using System;\n#if UNITY_IOS && !UNITY_EDITOR\nusing System.Runtime.InteropServices;\n#endif\nusing UnityEngine;')
    patch('MemoryPicker81.cs','#endif\n            pickTicket81=0;',
          '#elif UNITY_IOS && !UNITY_EDITOR\n            if(pickTicket81!=0){R98PickClear(pickTicket81);}\n#endif\n            pickTicket81=0;')
    patch('MemoryPicker81.cs','#endif\n            picking39=false;',
          '#elif UNITY_IOS && !UNITY_EDITOR\n            pickTicket81=R98PickStart(gameObject.name,"PhotoResult81");\n            if(pickTicket81!=0)return;\n#endif\n            picking39=false;')
    patch('MemoryPicker81.cs',
          '#if UNITY_ANDROID && !UNITY_EDITOR\n                using(var bridge=new AndroidJavaClass(PickClass81))raw=bridge.CallStatic<sbyte[]>("take",pickTicket81);\n#endif\n                if(raw==null||raw.Length<16||raw.Length>6000000)throw new InvalidOperationException();\n                png=new byte[raw.Length];Buffer.BlockCopy(raw,0,png,0,raw.Length);',
          '#if UNITY_ANDROID && !UNITY_EDITOR\n                using(var bridge=new AndroidJavaClass(PickClass81))raw=bridge.CallStatic<sbyte[]>("take",pickTicket81);\n                if(raw==null||raw.Length<16||raw.Length>6000000)throw new InvalidOperationException();\n                png=new byte[raw.Length];Buffer.BlockCopy(raw,0,png,0,raw.Length);\n#elif UNITY_IOS && !UNITY_EDITOR\n                IntPtr ptr=R98PickTake(pickTicket81,out int len);\n                if(ptr==IntPtr.Zero||len<16||len>6000000){if(ptr!=IntPtr.Zero)R98Free(ptr);throw new InvalidOperationException();}\n                try{png=new byte[len];Marshal.Copy(ptr,png,0,len);}finally{R98Free(ptr);}\n#endif\n                if(png==null||png.Length<16||png.Length>6000000)throw new InvalidOperationException();')
    patch('GuideExperience.cs',
          '   catch(Exception){notice="사진 선택기를 열지 못했어요. 카메라로 촬영해 주세요.";}\n#else\n   notice="Android에서 사진을 선택할 수 있어요.";',
          '   catch(Exception){notice="사진 선택기를 열지 못했어요. 카메라로 촬영해 주세요.";}\n#elif UNITY_IOS && !UNITY_EDITOR\n   camera.StopCamera();\n   string dest=Path.Combine(Application.temporaryCachePath,"yaneodo-selected-photo.jpg");\n   if(R98PickFile(gameObject.name,"OnPhotoPicked",dest)==0){pickingOverlayPhoto=false;picking39=false;notice="사진 선택기를 열지 못했어요. 카메라로 촬영해 주세요.";}\n#else\n   notice="모바일 기기에서 사진을 선택할 수 있어요.";')
    patch('GuideBoxSearch.cs',
          '#endif\n        if(revision!=photoRevision39 || page!=Page.FindPhoto)yield break;',
          '#elif UNITY_IOS && !UNITY_EDITOR\n        byte[] boxPhoto=selected39.EncodeToJPG(92);\n        var ocrTask=System.Threading.Tasks.Task.Run(()=>AppleOcr99(boxPhoto));\n        while(!ocrTask.IsCompleted){\n            if(revision!=photoRevision39 || page!=Page.FindPhoto)yield break;\n            yield return null;\n        }\n        if(ocrTask.Status==System.Threading.Tasks.TaskStatus.RanToCompletion)numbers=ocrTask.Result??"";\n#endif\n        if(revision!=photoRevision39 || page!=Page.FindPhoto)yield break;')
    for rel in ['Yaneodo/Scenes/Main.unity','Yaneodo/Resources/Guided81/Manual.bytes',
                'Yaneodo/Resources/Phone86/Compare.bytes','Yaneodo/RibooIcon.png']:
        if (assets/rel).stat().st_size<128:raise ValueError('Missing asset '+rel)
    return dst

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--bundle',default='org.ppriboo.riboo.preview')
    p.add_argument('--team',default='')
    p.add_argument('--unity',type=Path,default=Path('/Applications/Unity/Hub/Editor')/VERSION/'Unity.app/Contents/MacOS/Unity')
    a=p.parse_args()
    out=a.out.expanduser().resolve()
    if out.exists() or UNITY in out.parents:p.error('Choose a NEW directory outside unity/')
    if not re.fullmatch(r'[a-zA-Z0-9-]+(\.[a-zA-Z0-9-]+){2,}',a.bundle):p.error('Invalid bundle ID')
    if not a.prepare_only and (sys.platform!='darwin' or not a.unity.is_file()):
        p.error('Install Unity '+VERSION+' with iOS Build Support on macOS or use --prepare-only')
    out.mkdir(parents=True)
    dst=prepare(out)
    print('Prepared:',dst,flush=True)
    if a.prepare_only:return
    export=out/'Xcode'
    env=dict(os.environ,RIBOO_XCODE=str(export),RIBOO_BUNDLE=a.bundle)
    if a.team:env['RIBOO_TEAM']=a.team
    env.setdefault('XDG_CACHE_HOME',str(Path.home()/'Library/Caches'))
    subprocess.run([str(a.unity),'-batchmode','-quit','-projectPath',str(dst),'-buildTarget','iOS',
                    '-executeMethod','Export98.Run','-logFile',str(out/'unity-ios.log')],
                   env=env,check=True)
    if not (export/'Unity-iPhone.xcodeproj/project.pbxproj').exists():sys.exit('Check unity-ios.log')
    print('Open:',export/'Unity-iPhone.xcodeproj')
if __name__=='__main__':main()
