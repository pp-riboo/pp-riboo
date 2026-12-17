set -eu
export RIBOO_DOMAIN=127.0.0.1:18654
export XDG_CONFIG_HOME="$PWD/.venv/tls"
export XDG_DATA_HOME="$PWD/.venv/tls"
export CURL_CA_BUNDLE="$PWD/.venv/tls/fullchain.pem"
sed -e 's|/etc/caddy/riboo/|.venv/tls/|g' -e 's/127.0.0.1:8000/127.0.0.1:18653/' -e '1a\
    admin off
' Caddyfile > .venv/tls/Caddyfile
.venv/tls/caddy validate --config .venv/tls/Caddyfile
.venv/bin/python -c 'import service, secrets, uvicorn; uvicorn.run(service.create_app(open("guide-library.json","rb").read(),secrets.token_urlsafe(32)),host="127.0.0.1",port=18653)' &
api=$!
.venv/tls/caddy run --config .venv/tls/Caddyfile >.venv/tls/run.log 2>&1 &
proxy=$!
trap 'kill "$proxy" "$api" 2>/dev/null || true; wait' EXIT
sleep 1
./smoke.sh http://127.0.0.1:18653
./smoke.sh "https://$RIBOO_DOMAIN"
