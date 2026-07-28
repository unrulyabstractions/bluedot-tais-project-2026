#!/usr/bin/env bash
# Continuous progress monitor for boxes A (axis) + B (FT). Appends a timestamped
# line per box every 2 min to cloud/.monitor.log, flagging training/generation
# progress, errors, and result-on-HF. Runs ~5h then exits (watchdogs still cap cost).
export PATH="$HOME/.local/bin:$PATH"
export VASTAI_API_KEY="$(cat "$HOME/.config/vastai/vast_api_key" 2>/dev/null)"
cd "$(dirname "$0")/.." || exit 1
LOG=cloud/.monitor.log
py=.venv/bin/python
sshd() {
  local h p; read h p < <(vastai show instance "$1" --raw 2>/dev/null | $py -c \
    "import sys,json;d=json.load(sys.stdin);print(d.get('ssh_host',''),d.get('ssh_port',''))" 2>/dev/null)
  [ -z "$h" ] && return 1
  ssh -F /dev/null -o StrictHostKeyChecking=no -o ConnectTimeout=12 -o BatchMode=yes -p "$p" "root@$h" "$2" 2>/dev/null
}
echo "=== monitor started $(date) ===" >> "$LOG"
for i in $(seq 1 150); do
  ts=$(date +%H:%M:%S)
  AID=$(cat cloud/.A_instance 2>/dev/null); BID=$(cat cloud/.ftB_instance 2>/dev/null)
  if [ -n "$AID" ]; then
    a=$(sshd "$AID" "grep -oiE 'STAGE [0-9]|Processed prompts: *[0-9]+%|ALL_DONE|Error|Traceback' /workspace/a.log 2>/dev/null | tail -1 | tr -d '\r'; printf ' gpu='; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null|head -1; printf ' vecs='; ls /workspace/out/vectors 2>/dev/null|wc -l; printf ' DONE='; test -f /workspace/DONE && echo Y||echo N")
    echo "[$ts] A(${AID}): ${a:-unreachable/booting}" >> "$LOG"
  fi
  if [ -n "$BID" ]; then
    b=$(sshd "$BID" "grep -oiE \"'loss': [0-9.]+|[0-9]+/[0-9]+ \[|ADAPTER_SAVED=[a-z]+|Error|Traceback|Downloading\" /workspace/ft.log 2>/dev/null | tail -1 | tr -d '\r'; printf ' gpu='; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null|head -1; printf ' SAVED='; cat /workspace/SAVED 2>/dev/null")
    echo "[$ts] B(${BID}): ${b:-unreachable/booting}" >> "$LOG"
  fi
  # stop early if both are gone (destroyed by watchdogs on completion)
  [ -z "$AID$BID" ] && break
  sleep 120
done
echo "=== monitor exited $(date) ===" >> "$LOG"
