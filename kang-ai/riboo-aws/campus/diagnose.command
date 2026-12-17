#!/bin/bash
set -eu
ssh -T -o StrictHostKeyChecking=yes gpuuser@gpu.example.org 'bash -s' <<'REMOTE'
set -euo pipefail
umask 077
cd ~/lego-ai/service/v5/camera-r3
unit=riboo-camera-r3.service
dir="$XDG_RUNTIME_DIR/systemd/user/$unit.d"
mkdir -p "$dir"
conf="$dir/89-riboo-diagnostic.conf"
test ! -e "$conf"
log=$(mktemp "$XDG_RUNTIME_DIR/riboo-r3-XXXXXX")
cleanup() {
    rm -f "$conf"
    systemctl --user daemon-reload
    systemctl --user restart "$unit" || echo "check R3 status"
    tail -45 "$log"
    rm -f "$log"
    systemctl --user --no-pager is-active "$unit" riboo-aws-r3 riboo-v5
}
trap cleanup EXIT
printf '[Service]\nStandardError=append:%s\nRestart=no\n' "$log" > "$conf"
systemctl --user daemon-reload
systemctl --user restart "$unit"
python3 -B - <<'PY'
import io,photo_client
from PIL import Image,ImageDraw
im=Image.new('RGB',(512,512),'white')
d=ImageDraw.Draw(im)
d.rectangle((140,180,370,320),fill='#486e99')
d.ellipse((185,225,230,270),fill='#aaccee')
b=io.BytesIO()
im.save(b,'JPEG',quality=94)
print(photo_client.request('truck-01',b.getvalue()))
PY
sleep 2
REMOTE
