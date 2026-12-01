import os, shutil, subprocess

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
SRC_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
REPO = os.path.join(BRAIN, "scratch", "repo_live")
DEST = os.path.join(REPO, "live march analysis", "10_adaptive_30cagr_checkpoint_v1")
os.makedirs(DEST, exist_ok=True)

# Copy blueprint artifact
shutil.copy2(os.path.join(BRAIN, "adaptive_30cagr_system_blueprint.md"), os.path.join(DEST, "adaptive_30cagr_system_blueprint.md"))

# Copy all scripts and JSON outputs (skip binary 1GB pkl & __pycache__)
copied = ["adaptive_30cagr_system_blueprint.md"]
for fn in sorted(os.listdir(SRC_DIR)):
    if fn.endswith((".py", ".json", ".md", ".csv")):
        shutil.copy2(os.path.join(SRC_DIR, fn), os.path.join(DEST, fn))
        copied.append(fn)

print(f"Copied {len(copied)} checkpoint files -> {DEST}")
for cmd in [
    ["git", "add", "live march analysis/10_adaptive_30cagr_checkpoint_v1"],
    ["git", "commit", "-m", "checkpoint: save adaptive 30% CAGR raw-material blueprint, scripts, and 10-gate audit (v1)"],
    ["git", "push", "origin", "main"],
]:
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    print(cmd[1], "rc=", res.returncode, res.stdout.strip()[:200], res.stderr.strip()[:200])
