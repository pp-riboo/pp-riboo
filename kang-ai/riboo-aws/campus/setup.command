#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test -s "$HOME/.ssh/riboo-v5-worker"
test -s bridge.py
test -s riboo-aws-r3.service
{
  base64 < "$HOME/.ssh/riboo-v5-worker" | tr -d '\n'
  echo
  base64 < bridge.py | tr -d '\n'
  echo
  base64 < riboo-aws-r3.service | tr -d '\n'
  echo
} | ssh -T -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ConnectTimeout=12 gpuuser@gpu.example.org '
set -eu
umask 077
test "$(id -un)" = gpuuser
cd "$HOME/lego-ai/service/v5"
systemctl --user --no-pager is-active riboo-v5.service riboo-camera-r3.service
test -S runtime/camera-r3/photo.sock && test -S runtime/pairs-v1/v5.sock || exit 1
test ! -L aws-r3
mkdir -p aws-r3 "$HOME/.ssh" "$HOME/.config/systemd/user"
tmp=$(mktemp -d aws-r3/setup.XXXXXXXX)
trap "rm -f $tmp/key $tmp/bridge $tmp/unit; rmdir $tmp" EXIT
read -r line; printf %s "$line" | base64 -d > "$tmp/key"
read -r line; printf %s "$line" | base64 -d > "$tmp/bridge"
read -r line; printf %s "$line" | base64 -d > "$tmp/unit"
unset line
put() {
    if test -e "$2" || test -L "$2"; then
        if test -L "$2" || ! cmp -s "$1" "$2"; then echo "Existing file differs: $2"; exit 1; fi
    else
        install -m 600 "$1" "$2"
    fi
}
put "$tmp/key" "$HOME/.ssh/riboo-v5-worker"
put "$tmp/bridge" aws-r3/bridge.py
/usr/bin/python3 -I -B aws-r3/bridge.py check
put "$tmp/unit" "$HOME/.config/systemd/user/riboo-aws-r3.service"
systemctl --user daemon-reload
systemctl --user --no-pager enable --now riboo-aws-r3.service
sleep 3
systemctl --user --no-pager is-active riboo-aws-r3.service
journalctl --user -u riboo-aws-r3.service --no-pager -n 4
'
