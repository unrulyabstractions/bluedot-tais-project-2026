#!/usr/bin/env bash
# fleet_status.sh — show status + ssh endpoint for every run in .fleet_rerun.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
HERE="$(cd "$(dirname "$0")" && pwd)"
FLEET="$HERE/.fleet_rerun"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
"$REPO_ROOT/.venv/bin/python" - "$FLEET" <<'PY'
import sys, json, subprocess
fleet = dict(l.strip().split("=",1) for l in open(sys.argv[1]) if "=" in l)
ids = {int(v): k for k,v in fleet.items()}
rows=[]; token=None
for _ in range(60):
    cmd=["vastai","show","instances-v1","--raw"]
    if token: cmd+=["--next-token",token]
    d=json.loads(subprocess.run(cmd,capture_output=True,text=True).stdout)
    rs = d if isinstance(d,list) else d.get("instances",d.get("results",[]))
    rows+=rs
    token = d.get("next_token") if isinstance(d,dict) else None
    if not token or not rs: break
byid={r["id"]:r for r in rows if isinstance(r,dict) and "id" in r}
for iid,run in sorted(ids.items(), key=lambda x:x[1]):
    r=byid.get(iid)
    if not r: print(f"{run:22s} {iid}  <not-listed>"); continue
    st=r.get("actual_status") or r.get("cur_state") or "?"
    host=r.get("ssh_host") or r.get("public_ipaddr") or "-"
    port=r.get("ssh_port") or "-"
    dph=r.get("dph_total",0)
    gpu=r.get("gpu_name","?")
    print(f"{run:22s} {iid}  {st:12s} {gpu:18s} ${dph:.2f}/hr  ssh {host}:{port}")
PY
