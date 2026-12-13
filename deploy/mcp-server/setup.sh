#!/usr/bin/env bash
# One-time setup of the Nifty Dashboard Read-Only MCP Server on Ubuntu/Debian
# (tested for Oracle Cloud Always Free VM.Standard.E2.1.Micro alongside order-proxy).
#
# Usage (as root):
#   curl -fsSL https://raw.githubusercontent.com/adi-git01/nifty-dashboard/main/deploy/mcp-server/setup.sh | sudo bash
#
# Optional environment overrides:
#   REPO_URL="https://github.com/adi-git01/nifty-dashboard.git"   # or https://<PAT>@github.com/... for private repo
#   MCP_PORT=8765
#   CF_TUNNEL_TOKEN="<named-cloudflare-tunnel-token>"             # optional permanent custom domain tunnel
#   ENABLE_QUICK_TUNNEL=1                                         # default 1 -> instant free HTTPS URL via Cloudflare
#   MCP_PUBLIC_BIND=0                                             # set 1 ONLY if exposing port directly via Caddy/IP
set -euo pipefail

DIR="/opt/nifty-mcp"
REPO_DIR="$DIR/repo"
VENV_DIR="$DIR/venv"
REPO_URL="${REPO_URL:-https://github.com/adi-git01/nifty-dashboard.git}"
MCP_PORT="${MCP_PORT:-8765}"
ENABLE_QUICK_TUNNEL="${ENABLE_QUICK_TUNNEL:-1}"
MCP_HOST="127.0.0.1"
[ "${MCP_PUBLIC_BIND:-0}" = "1" ] && MCP_HOST="0.0.0.0"

apt-get update -y >/dev/null
apt-get install -y git python3 python3-venv python3-pip curl ca-certificates >/dev/null

id -u niftymcp >/dev/null 2>&1 || useradd --system --create-home --home-dir "$DIR" --shell /usr/sbin/nologin niftymcp
mkdir -p "$DIR"
chown niftymcp:niftymcp "$DIR"

# 1. Clone or fast-forward dashboard repo
if [ -d "$REPO_DIR/.git" ]; then
  sudo -u niftymcp git -C "$REPO_DIR" fetch origin main
  sudo -u niftymcp git -C "$REPO_DIR" reset --hard origin/main
else
  sudo -u niftymcp git clone --depth 1 --branch main "$REPO_URL" "$REPO_DIR"
fi

# 2. Lightweight Python venv (only MCP + data deps, no heavy Streamlit/Plotly needed on VM)
if [ ! -d "$VENV_DIR" ]; then
  sudo -u niftymcp python3 -m venv "$VENV_DIR"
fi
sudo -u niftymcp "$VENV_DIR/bin/pip" install --quiet --upgrade pip
sudo -u niftymcp "$VENV_DIR/bin/pip" install --quiet "mcp>=1.6.0" uvicorn pandas pyarrow numpy scipy

# 3. Generate random Bearer auth token (persisted in /opt/nifty-mcp/env)
if [ ! -f "$DIR/env" ]; then
  TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
  printf 'MCP_AUTH_TOKEN=%s\nMCP_HOST=%s\nMCP_PORT=%s\nDASHBOARD_ROOT=%s\nMCP_ALLOW_QUERY_TOKEN=0\n' \
    "$TOKEN" "$MCP_HOST" "$MCP_PORT" "$REPO_DIR" > "$DIR/env"
  chown niftymcp:niftymcp "$DIR/env"
  chmod 600 "$DIR/env"
fi
# shellcheck disable=SC1090
. "$DIR/env"

# 4. Systemd service for MCP server
cat > /etc/systemd/system/nifty-mcp.service <<UNIT
[Unit]
Description=Nifty Dashboard Read-Only MCP Server (Streamable HTTP)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=niftymcp
Group=niftymcp
WorkingDirectory=$REPO_DIR
EnvironmentFile=$DIR/env
ExecStart=$VENV_DIR/bin/python $REPO_DIR/dashboard_mcp.py --transport streamable-http --host \${MCP_HOST} --port \${MCP_PORT}
Restart=always
RestartSec=3
NoNewPrivileges=yes

[Install]
WantedBy=multi-user.target
UNIT

# 5. Systemd timer to git-pull fresh EOD data every 30 min (also keeps Oracle Free VM active!)
cat > /etc/systemd/system/nifty-mcp-sync.service <<UNIT
[Unit]
Description=Sync Nifty Dashboard EOD data from GitHub
After=network-online.target

[Service]
Type=oneshot
User=niftymcp
Group=niftymcp
WorkingDirectory=$REPO_DIR
ExecStart=/usr/bin/git -C $REPO_DIR pull --ff-only origin main
UNIT

cat > /etc/systemd/system/nifty-mcp-sync.timer <<UNIT
[Unit]
Description=Pull Nifty Dashboard EOD data every 30 minutes

[Timer]
OnBootSec=2min
OnUnitActiveSec=30min
Persistent=true

[Install]
WantedBy=timers.target
UNIT

systemctl daemon-reload
systemctl enable --now nifty-mcp.service
systemctl enable --now nifty-mcp-sync.timer

# 6. Install Cloudflare Tunnel for instant valid HTTPS (zero open Oracle firewall ports needed!)
TUNNEL_URL=""
if ! command -v cloudflared >/dev/null 2>&1; then
  ARCH="$(dpkg --print-architecture)"
  curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${ARCH}.deb" -o /tmp/cloudflared.deb
  dpkg -i /tmp/cloudflared.deb >/dev/null
  rm -f /tmp/cloudflared.deb
fi

if [ -n "${CF_TUNNEL_TOKEN:-}" ]; then
  # Named permanent Cloudflare Tunnel (recommended for permanent custom URL)
  printf 'CF_TUNNEL_TOKEN=%s\n' "$CF_TUNNEL_TOKEN" > "$DIR/cf_env"
  chown niftymcp:niftymcp "$DIR/cf_env"
  chmod 600 "$DIR/cf_env"
  cat > /etc/systemd/system/nifty-mcp-tunnel.service <<UNIT
[Unit]
Description=Cloudflare Named Tunnel for Nifty Dashboard MCP
After=network-online.target nifty-mcp.service
Wants=network-online.target

[Service]
User=niftymcp
EnvironmentFile=$DIR/cf_env
ExecStart=/usr/bin/cloudflared tunnel --no-autoupdate run --token \${CF_TUNNEL_TOKEN}
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
  systemctl daemon-reload
  systemctl enable --now nifty-mcp-tunnel.service
  TUNNEL_URL="https://<your-cloudflare-hostname>/mcp"
elif [ "$ENABLE_QUICK_TUNNEL" = "1" ]; then
  cat > /etc/systemd/system/nifty-mcp-tunnel.service <<UNIT
[Unit]
Description=Cloudflare Quick HTTPS Tunnel for Nifty Dashboard MCP
After=network-online.target nifty-mcp.service
Wants=network-online.target

[Service]
User=niftymcp
ExecStart=/usr/bin/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:${MCP_PORT}
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
  systemctl daemon-reload
  systemctl enable --now nifty-mcp-tunnel.service
  sleep 4
  TUNNEL_HOST="$(journalctl -u nifty-mcp-tunnel.service -n 50 --no-pager | grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' | tail -n 1 || true)"
  [ -n "$TUNNEL_HOST" ] && TUNNEL_URL="${TUNNEL_HOST}/mcp"
fi

echo
echo "======================================================================"
echo " Nifty Dashboard MCP Server is LIVE!"
echo "----------------------------------------------------------------------"
echo " Local health check : curl -s http://127.0.0.1:${MCP_PORT}/health"
if [ -n "$TUNNEL_URL" ]; then
echo " Remote HTTPS URL   : ${TUNNEL_URL}"
fi
echo " Bearer Token       : ${MCP_AUTH_TOKEN}"
echo "   (saved securely in ${DIR}/env — treat as a password!)"
echo
echo " Copy-paste MCP config (Antigravity / Claude / Cursor / OpenCode):"
echo " {"
echo "   \"mcpServers\": {"
echo "     \"nifty-dashboard\": {"
echo "       \"serverUrl\": \"${TUNNEL_URL:-https://<your-domain>/mcp}\","
echo "       \"headers\": { \"Authorization\": \"Bearer ${MCP_AUTH_TOKEN}\" }"
echo "     }"
echo "   }"
echo " }"
echo "======================================================================"
