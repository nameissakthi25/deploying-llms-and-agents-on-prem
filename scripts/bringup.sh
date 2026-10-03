#!/usr/bin/env bash
# Bring the whole demo up on the box, after a resume.
#
#   bash scripts/bringup.sh <public-ip> <jupyter-token>
#
# Run it ON the box. Resume hands you a new IP every time, and four things
# need to know it, so this takes it as an argument rather than guessing.
set -uo pipefail

HOST="${1:?usage: bringup.sh <public-ip> <jupyter-token>}"
TOKEN="${2:?usage: bringup.sh <public-ip> <jupyter-token>}"
cd /home/ubuntu/dj-session

echo "== containers"
sudo docker start vllm phoenix >/dev/null 2>&1 || true
sudo docker ps --format '   {{.Names}}  {{.Status}}'

echo "== .env"
# vLLM and Phoenix are reached over LOOPBACK from the box itself; only the link
# the BROWSER follows needs the public address. These are rewritten every time
# because rsync from a laptop happily copies a .env pointing at a dead IP, and
# the failure then looks like "the model is down" rather than "wrong host".
sed -i "s|^VLLM_BASE_URL=.*|VLLM_BASE_URL=http://127.0.0.1:8000/v1|" .env
sed -i "s|^PHOENIX_COLLECTOR_ENDPOINT=.*|PHOENIX_COLLECTOR_ENDPOINT=http://127.0.0.1:6006/v1/traces|" .env
sed -i "s|^PHOENIX_PUBLIC_URL=.*|PHOENIX_PUBLIC_URL=http://${HOST}:6006|" .env
grep -q '^PHOENIX_PUBLIC_URL=' .env || echo "PHOENIX_PUBLIC_URL=http://${HOST}:6006" >> .env
grep -E '^(VLLM_BASE_URL|PHOENIX_COLLECTOR_ENDPOINT|PHOENIX_PUBLIC_URL)=' .env | sed 's/^/   /'

echo "== waiting for the model (loads from cache, ~4 min)"
for i in $(seq 1 60); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "   model ready after ~$((i*10))s"
    break
  fi
  sleep 10
done
curl -s http://127.0.0.1:8000/v1/models | head -c 120; echo

echo "== jupyter"
mkdir -p /home/ubuntu/.jupyter
cat > /home/ubuntu/.jupyter/jupyter_lab_config.py <<CFG
c.ServerApp.ip = "0.0.0.0"
c.ServerApp.port = 8888
c.ServerApp.open_browser = False
c.ServerApp.root_dir = "/home/ubuntu/dj-session"
c.ServerApp.allow_remote_access = True
c.ServerApp.token = "${TOKEN}"
c.ServerApp.password = ""
CFG
pkill -f "jupyter-lab" 2>/dev/null || true
sleep 1
setsid nohup .venv/bin/jupyter lab > /tmp/jupyter.log 2>&1 < /dev/null & disown || true

echo "== chainlit  (GUARD_BACKEND=${GUARD_BACKEND:-pii})"
pkill -f "chainlit run" 2>/dev/null || true
sleep 1
# pii = injection phrases AND Presidio-backed PII detection. Costs ~10ms and
# 788MB of venv, and is the only backend that catches a person's name.
GUARD_BACKEND="${GUARD_BACKEND:-pii}" setsid nohup .venv/bin/chainlit run ui/app.py \
  --host 0.0.0.0 --port 8001 --headless \
  > /tmp/chainlit.log 2>&1 < /dev/null & disown || true

sleep 25

echo "== check (status alone lies -- these check content type too)"
for spec in "8888:/lab?token=${TOKEN}:text/html" "8001:/:text/html" "6006:/:text/html"; do
  port="${spec%%:*}"; rest="${spec#*:}"; path="${rest%%:*}"; want="${rest##*:}"
  got=$(curl -s -D- -o /dev/null --max-time 20 "http://127.0.0.1:${port}${path}" \
        | tr -d '\r' | awk -F': ' 'tolower($1)=="content-type"{print $2}' | head -1)
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 "http://127.0.0.1:${port}${path}")
  case "$got" in *"$want"*) mark="ok  ";; *) mark="BAD ";; esac
  printf "   %s port %-5s http=%s  %s\n" "$mark" "$port" "$code" "${got:-none}"
done

cat <<URLS

== open these
   notebook  http://${HOST}:8888/lab?token=${TOKEN}
   dj        http://${HOST}:8001
   traces    http://${HOST}:6006

   Wake the Spotify web player before demo 3: open the tab, press play once.
URLS
