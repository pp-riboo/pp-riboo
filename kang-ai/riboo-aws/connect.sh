#!/bin/bash
# Mac SSH helper. Keep the host key pinned to this instance even when its IP changes.
set -euo pipefail
addr=${RIBOO_IPV4:-192.0.2.10}
[[ "$addr" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] || exit 1
opts=(
  -o IdentitiesOnly=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes
  -o UserKnownHostsFile="$HOME/.ssh/example-riboo-known_hosts"
  -o HostKeyAlias=192.0.2.10 -o HostKeyAlgorithms=ssh-ed25519
  -o ForwardAgent=no -i "$HOME/.ssh/example-riboo-seoul.pem"
)
if [[ ${1:-} == --tunnel ]]; then
  exec ssh "${opts[@]}" -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18000:127.0.0.1:8000 "ubuntu@$addr"
fi
exec ssh "${opts[@]}" "ubuntu@$addr" "$@"
