"""Create and build the isolated mobile preview without changing either git checkout."""
import build81 as base
import shutil,sys
from pathlib import Path
W=base.W
A=base.A
SOURCE=base.DEST;ROOT=W/'tmp/u87';AS=ROOT/'Assets';Y=AS/'Yaneodo'
RT=Y/'Runtime';RES=Y/'Resources';ED=Y/'Editor';PL=AS/'Plugins/Android'
PKG='org.ppriboo.yaneodo.lab87'
QA=A/'private/v87/qa'
OUT=ROOT/'Builds/guide-preview'
P=A/'private'
def guard():
    assert SOURCE==W/'tmp/u81' and ROOT==W/'tmp/u87'
    for x in (SOURCE,ROOT,A,QA,OUT,PL):
        assert x.resolve()==x and x.is_relative_to(W)
    assert (SOURCE/'.lab81').is_file()
def init():
    guard()
    if not ROOT.exists():
        for name in ('Assets','Packages','ProjectSettings'):
            top=SOURCE/name
            assert top.is_dir() and top.resolve()==top and all(p==p.resolve() for p in top.rglob('*'))
        ROOT.mkdir(exist_ok=False)
        for name in ('Assets','Packages','ProjectSettings'):shutil.copytree(SOURCE/name,ROOT/name)
        (ROOT/'.lab81').write_text('Inherited batch interface.\n','utf8')
        (ROOT/'.lab87').write_text('Isolated student and mobile preview.\n','utf8')
    assert (ROOT/'.lab87').is_file()
def original(dest):
    guard()
    assert (ROOT/'.lab87').is_file() and dest.resolve()==dest and dest.is_relative_to(AS)
    source=SOURCE/dest.relative_to(ROOT)
    assert source.resolve()==source
    return source.read_text('utf-8-sig')
def update(dest,s):
    assert dest.resolve()==dest and dest.is_relative_to(AS) and (ROOT/'.lab87').is_file()
    if not dest.exists() or dest.read_text('utf8')!=s:dest.write_text(s,'utf8',newline='\n')
def replace(s,a,b,n=1):
    assert s.count(a)==n,(a,s.count(a))
    return s.replace(a,b)
def stage():
    init()
    file=ED/'BuildTools.cs'
    text=original(file)
    for a,b in [('리부 가이드 81','리부 가이드'),('0.2.81-preview','0.2.87-preview'),('bundleVersionCode = 81;','bundleVersionCode = 87;'),('org.ppriboo.yaneodo.lab81',PKG),('requirement = ARCoreSettings.Requirement.Required','requirement = ARCoreSettings.Requirement.Optional')]:
        text=replace(text,a,b)
    text=replace(text,'if (report.summary.result != BuildResult.Succeeded', '''foreach (var step in report.steps)
                foreach (var msg in step.messages)
                    if (msg.type == LogType.Error || msg.type == LogType.Exception) {
                        var line=System.Text.RegularExpressions.Regex.Replace(msg.content, @"[a-zA-Z]:[\\\\/]\\S+", "[file]");
                        Debug.Log("LAB81 BUILDERR "+line.Substring(0, Math.Min(line.Length,154)));
                    }
            if (report.summary.result != BuildResult.Succeeded''')
    update(file,text)
def run(mode):
    guard()
    base.DEST=ROOT;base.OUT=OUT;base.TEMP=ROOT/'buildtmp';base.check=guard
    base.run(mode)
if __name__=='__main__':
    stage()
    if len(sys.argv)>1 and sys.argv[1]!='copy':run(sys.argv[1])
