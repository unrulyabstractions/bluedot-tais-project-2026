#!/usr/bin/env bash
# Continuous monitor: A (proper axis) + v3 gate (phase-1 EM). Logs every 3 min.
export PATH="$HOME/.local/bin:$PATH"
export VASTAI_API_KEY="$(cat "$HOME/.config/vastai/vast_api_key" 2>/dev/null)"
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=cloud/.live_monitor.log
sshd(){ local h pt; read h pt < <(vastai show instance "$1" --raw 2>/dev/null | $PY -c "import sys,json;d=json.load(sys.stdin);print(d.get('ssh_host',''),d.get('ssh_port',''))" 2>/dev/null); [ -z "$h" ] && return 1; ssh -F /dev/null -o StrictHostKeyChecking=no -o ConnectTimeout=12 -o BatchMode=yes -p "$pt" "root@$h" "$2" 2>/dev/null; }
while true; do
  TS=$(date '+%H:%M:%S')
  ABOX=$(cat cloud/.A_instance 2>/dev/null); GBOX=$(cat cloud/.vast_instance_id 2>/dev/null)
  AAXIS=$($PY -c "from huggingface_hub import HfApi;print('YES' if any(f.endswith('axis.pt') for f in HfApi().list_repo_files('unrulyabstractions/qwen2.5-32b-assistant-axis-proper',repo_type='dataset')) else 'no')" 2>/dev/null)
  ASTAGE=$(sshd "$ABOX" 'echo "$(grep -aoE "RESUMED [0-9]+|STAGE [0-9]|S[0-9]_RC=[0-9]|ALL_DONE" /workspace/a.log 2>/dev/null|tail -1) acts=$(ls /workspace/out/activations 2>/dev/null|wc -l) vec=$(ls /workspace/out/vectors 2>/dev/null|wc -l) gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader|head -1)"' 2>/dev/null)
  GSTAT=$(sshd "$GBOX" 'D=/root/bluedot-tais-project-2026/outputs/qwen3-32b-finance-v3; echo "done=[$(ls $D/PHASE_*_DONE 2>/dev/null|xargs -n1 basename 2>/dev/null|tr "\n" " ")] $(tr "\r" "\n" < /root/geometry_v3.log 2>/dev/null|grep -aoE "PHASE [0-9a-z]+ START|generate: *[0-9]+%|role vector|Scoring roles: *[0-9]+%"|tail -1) $([ -f /root/GEOMETRY_DONE ] && echo GEOMETRY_DONE)"' 2>/dev/null)
  echo "$TS | A[$ABOX]: ${ASTAGE:-unreachable} axis_hf=$AAXIS | v3geom[$GBOX]: ${GSTAT:-unreachable}" >> "$LOG"
  echo "$AAXIS $GSTAT" | grep -q "YES.*GEOMETRY_DONE" && { echo "$TS BOTH DONE" >> "$LOG"; break; }
  sleep 180
done
