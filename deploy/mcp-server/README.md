# Hosting Nifty Dashboard MCP on Your Free Oracle Cloud Ubuntu VM

This exposes all **8 read-only deterministic dashboard tools** (`screen_stocks`, `get_stock_dossier`, `get_market_regime`, `get_model_books`, `get_sub_industry_cycle`, `get_scans_and_breakouts`, `audit_portfolio`, `get_journal_insights`) over **Streamable HTTP MCP** so **any LLM client** (Antigravity, Claude Desktop/Mobile, ChatGPT, Cursor, OpenCode) can query your dashboard and compose it with **Kite MCP** + web search.

Runs peacefully on the **exact same Oracle Cloud Always Free Ubuntu VM** as your existing `order-proxy` (zero port conflict: `order-proxy` uses `8443`, `nifty-mcp` binds `127.0.0.1:8765`).

---

## Option A — 1-Command Install on Your Oracle Ubuntu VM (~3 minutes)

SSH into your Oracle VM (`ssh -i <key> ubuntu@<public IP>`) and run:

```bash
curl -fsSL https://raw.githubusercontent.com/adi-git01/nifty-dashboard/main/deploy/mcp-server/setup.sh | sudo bash
```

*(If the repo is private, supply a read-only GitHub PAT: `sudo REPO_URL="https://<PAT>@github.com/adi-git01/nifty-dashboard.git" bash setup.sh`.)*

### What the installer sets up automatically:
1. **`nifty-mcp.service`** — Runs `dashboard_mcp.py` on `127.0.0.1:8765` protected by a random 32-byte `MCP_AUTH_TOKEN` stored in `/opt/nifty-mcp/env` (`chmod 600`).
2. **`nifty-mcp-sync.timer`** — Runs `git pull --ff-only origin main` every 30 minutes so your VM always reflects the latest GitHub Actions EOD run **without restarting** (mtime-cached). As a bonus, periodic activity prevents Oracle Free Tier idle reclamation.
3. **`nifty-mcp-tunnel.service`** — Runs `cloudflared` for instant valid **`https://.../mcp`** with **zero open firewall ports** required in Oracle's Security List!

> **Permanent URL Tip:** A quick `trycloudflare.com` URL works immediately for testing, but changes if the VM reboots. For a **permanent free URL** (`https://mcp.yourdomain.com/mcp`), create a free Cloudflare Zero Trust Tunnel pointing to `http://127.0.0.1:8765`, copy its token, and re-run with `sudo CF_TUNNEL_TOKEN="<token>" bash setup.sh`.

---

## Option B — Local Desktop / Antigravity (`stdio`, Zero Server Needed)

To connect locally directly from your Windows PC without a VM:

```json
{
  "mcpServers": {
    "nifty-dashboard": {
      "command": "uv",
      "args": [
        "run", "--with", "mcp>=1.6.0", "--with", "pandas", "--with", "pyarrow",
        "--with", "numpy", "--with", "scipy",
        "python", "C:/path/to/nifty-dashboard/dashboard_mcp.py", "--transport", "stdio"
      ]
    }
  }
}
```

---

## Useful VM Operations
* **Check status:** `sudo systemctl status nifty-mcp nifty-mcp-tunnel nifty-mcp-sync.timer`
* **Health check:** `curl -s http://127.0.0.1:8765/health`
* **See Quick Tunnel URL:** `journalctl -u nifty-mcp-tunnel -n 40 --no-pager | grep trycloudflare`
* **Show Bearer token:** `sudo cat /opt/nifty-mcp/env`
* **Force immediate EOD sync:** `sudo systemctl start nifty-mcp-sync.service`
