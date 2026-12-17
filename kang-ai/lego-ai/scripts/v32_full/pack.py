#!/usr/bin/env python3
"""Pack only source libraries, MPDs, this workflow and installed ImportLDraw addon for Linux."""
import argparse, os, subprocess, sys, tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
MAC_BLENDER=Path.home()/'blender/blender-4.2.1-macos-arm64/Blender.app/Contents/MacOS/Blender'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--blender',type=Path,default=MAC_BLENDER);p.add_argument('--addon-dir',type=Path,help='Installed io_scene_importldraw package or .py file');p.add_argument('--output',type=Path,default=ROOT/'v32_full_inputs.tar');a=p.parse_args()
    out=a.output.expanduser().resolve();partial=out.with_name(out.name+'.partial');
    if out.exists() or partial.exists():raise RuntimeError('Archive exists: '+str(out)+' (or .partial). Use --output or move the old archive.')
    for rel in ['assets/omr','assets/ldraw/parts','assets/ldraw/p','assets/ldraw/LDConfig.ldr','assets/shadow/parts']:
        if not (ROOT/rel).exists():raise RuntimeError('Missing source: '+str(ROOT/rel))
    subprocess.run([sys.executable,str(HERE/'generate.py'),'--plan-only'],cwd=ROOT,check=True)
    if a.addon_dir: addon=a.addon_dir.expanduser().resolve()
    else:
        expr="import bpy, importlib; bpy.ops.preferences.addon_enable(module='io_scene_importldraw'); m=importlib.import_module('io_scene_importldraw'); print('LEGO_ADDON_FILE='+m.__file__)"
        cp=subprocess.run([str(a.blender.expanduser()),'-b','--python-exit-code','1','--python-expr',expr],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True)
        paths=[s.split('=',1)[1].strip() for s in cp.stdout.splitlines() if s.startswith('LEGO_ADDON_FILE=')]
        if len(paths)!=1:raise RuntimeError('Cannot identify ImportLDraw: '+cp.stdout)
        addon=Path(paths[0]).resolve();addon=addon.parent if addon.name=='__init__.py' else addon
    if addon.name not in ('io_scene_importldraw','io_scene_importldraw.py') or not addon.exists():raise RuntimeError('Expected io_scene_importldraw package/file: '+str(addon))
    print('[ADDON]',addon,flush=True)
    with tempfile.TemporaryDirectory(prefix='lego_full_pack_') as tmp:
        tmp=Path(tmp);dest=tmp/'assets/v32_full_blender_scripts/addons';dest.mkdir(parents=True);(dest/addon.name).symlink_to(addon,target_is_directory=addon.is_dir())
        # Dereference source-library symlinks so the archive is self-contained on Linux.
        cmd=['tar','-h','-cf',str(partial),'--exclude=__pycache__','--exclude=.DS_Store','-C',str(ROOT),'scripts/v32_full','assets/omr','assets/ldraw','assets/shadow','results/v32_full/full_v32_312_plan.json','-C',str(tmp),'assets/v32_full_blender_scripts']
        print('[PACK] Writing one archive:',partial,flush=True)
        subprocess.run(cmd,check=True,env={**os.environ,'COPYFILE_DISABLE':'1'})
        partial.rename(out)
    print('[PACK PASS]',out,'bytes=',out.stat().st_size,flush=True)

if __name__=='__main__':
    try:main()
    except (OSError,RuntimeError,subprocess.SubprocessError) as e:print('[FAIL]',e,file=sys.stderr);sys.exit(1)
