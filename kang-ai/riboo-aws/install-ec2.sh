#!/bin/bash
# Fresh dedicated Ubuntu 24.04 EC2 only. Does not publish or open any ports.
set -euo pipefail
[[ $EUID == 0 && -f /etc/os-release ]] || exit 1
source /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 && "$(uname -m)" == x86_64 ]] || exit 1
cd "$(dirname "$0")"
app=/opt/riboo-pilot
conf=/etc/riboo-pilot
if [[ -e "$app" || -e "$conf" || -e /etc/systemd/system/riboo-pilot.service ]] || id riboo-pilot &>/dev/null; then
    echo "Existing installation or account. Inspect it before updating." >&2
    exit 1
fi
apt-get update
apt-get install -y python3-venv ca-certificates curl openssl
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
curl --proto '=https' --fail --silent --show-error --max-time 40 \
  https://truststore.pki.rds.amazonaws.com/ap-northeast-2/ap-northeast-2-bundle.pem -o "$tmp/seoul.pem"
openssl x509 -in "$tmp/seoul.pem" -noout -checkend 86400
python3 -m venv "$app/.venv"
"$app/.venv/bin/python" -m pip install --only-binary=:all: --require-hashes -r requirements.txt
useradd --system --user-group --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin riboo-pilot
install -d -m 0750 -g riboo-pilot "$conf"
install -m 0644 "$tmp/seoul.pem" "$conf/"
install -m 0644 service.py publish.py guide-library.json "$app/"
install -m 0755 smoke.sh "$app/"
install -m 0644 riboo-pilot.service /etc/systemd/system/
systemctl daemon-reload
echo "Installed. Run the registration step separately."
