#!/bin/bash
set -eu
ssh -T -o StrictHostKeyChecking=yes gpuuser@gpu.example.org 'bash -s' <<'REMOTE'
set -euo pipefail
umask 077
cd ~/lego-ai/service/v5/camera-r3
unit=riboo-camera-r3.service
/usr/bin/python3 -B - <<'PY'
import ast,sys,os,stat
from pathlib import Path
p=Path("pose_core.py")
assert not p.is_symlink() and p.stat().st_uid==os.getuid() and sys.version_info[:2]==(3,9)
src=p.read_bytes()
assert b'_riboo_zip39' not in src
helper=b'''
def _riboo_zip39(*args, strict=False):
    if not strict:
        yield from zip(*args)
        return
    from itertools import zip_longest
    marker=object()
    for group in zip_longest(*args,fillvalue=marker):
        if any(item is marker for item in group):
            raise ValueError("zip arguments have different lengths")
        yield group
'''
env={}
exec(helper,env)
z=env['_riboo_zip39']
assert list(z([1],[2],strict=True))==[(1,2)]
try: list(z([1],[],strict=True))
except ValueError: pass
else: raise RuntimeError('strict check failed')
lines=src.splitlines(True)
nodes=[n.func for n in ast.walk(ast.parse(src)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='zip' and any(k.arg=='strict' for k in n.keywords)]
assert any(n.lineno==774 for n in nodes)
for n in sorted(nodes,key=lambda n:(n.lineno,n.col_offset),reverse=True):
    i=n.lineno-1
    j=n.col_offset
    assert lines[i][j:j+3]==b'zip'
    lines[i]=lines[i][:j]+b'_riboo_zip39'+lines[i][j+3:]
new=b''.join(lines)+b'\n'+helper
compile(new,str(p),'exec')
with Path('pose_core.py.before-riboo39').open('xb') as f: f.write(src)
tmp=Path('pose_core.py.riboo39-new')
with tmp.open('xb') as f: f.write(new)
tmp.chmod(stat.S_IMODE(p.stat().st_mode))
tmp.replace(p)
print('Strict zip compatibility applied:',len(nodes))
PY
if ! systemctl --user restart "$unit"; then
    cp pose_core.py.before-riboo39 pose_core.py
    echo "Original restored"
    systemctl --user restart "$unit"
    exit 1
fi
systemctl --user --no-pager is-active "$unit" riboo-v5 riboo-aws-r3
REMOTE
