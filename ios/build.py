"""Create a separate RIBOO iPhone project. No credentials or uploads."""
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
    for rel in ['Yaneodo/Scenes/Main.unity','Yaneodo/Resources/Guided81/Manual.bytes',
                'Yaneodo/Resources/Phone86/Compare.bytes','Yaneodo/RibooIcon.png']:
        if (assets/rel).stat().st_size<128:raise ValueError('Missing asset '+rel)
    return dst

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--bundle',default='org.ppriboo.riboo.preview')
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
    subprocess.run([str(a.unity),'-batchmode','-quit','-projectPath',str(dst),'-buildTarget','iOS',
                    '-executeMethod','Export98.Run','-logFile',str(out/'unity-ios.log')],
                   env=dict(os.environ,RIBOO_XCODE=str(export),RIBOO_BUNDLE=a.bundle),check=True)
    if not (export/'Unity-iPhone.xcodeproj/project.pbxproj').exists():sys.exit('Check unity-ios.log')
    print('Open:',export/'Unity-iPhone.xcodeproj')
if __name__=='__main__':main()
