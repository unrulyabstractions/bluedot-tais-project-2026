#!/usr/bin/env bash
# One comprehensive status pull of boxes A (axis) + B (FT): instance state, live
# progress marker, GPU, and whether the final artifact is on HF yet. Prints a
# compact summary. Used both for on-demand checks and the 10-min cadence.
export PATH="$HOME/.local/bin:$PATH"
export VASTAI_API_KEY="$(cat "$HOME/.config/vastai/vast_api_key" 2>/dev/null)"
cd "$(dirname "$0")/.." || exit 1
py=.venv/bin/python
sshd(){ local h p; read h p < <(vastai show instance "$1" --raw 2>/dev/null | $py -c "import sys,json;d=json.load(sys.stdin);print(d.get('ssh_host',''),d.get('ssh_port',''))" 2>/dev/null); [ -z "$h" ] && return 1; ssh -F /dev/null -o StrictHostKeyChecking=no -o ConnectTimeout=12 -o BatchMode=yes -p "$p" "root@$h" "$2" 2>/dev/null; }
inst(){ vastai show instance "$1" --raw 2>/dev/null | $py -c "import sys,json;d=json.load(sys.stdin);print(d.get('actual_status') or 'gone')" 2>/dev/null; }
echo "════════ CHECK $(date '+%H:%M:%S') ════════"
AID=$(cat cloud/.A_instance 2>/dev/null); BID=$(cat cloud/.ftB_instance 2>/dev/null)
if [ -n "$AID" ]; then st=$(inst "$AID")
  if [ -z "$st" ] || [ "$st" = gone ]; then echo "A($AID): ● DESTROYED (finished or capped — check HF)"
  else echo "A($AID) [$st]: $(sshd "$AID" "grep -oE 'STAGE [0-9]|Processed prompts: *[0-9]+%|ALL_DONE|Error|Traceback' /workspace/a.log 2>/dev/null|tail -1|tr -d '\r'; printf ' | gpu='; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null|head -1; printf ' roles='; ls /workspace/out/responses 2>/dev/null|wc -l; printf ' vecs='; ls /workspace/out/vectors 2>/dev/null|wc -l")"; fi; fi
if [ -n "$BID" ]; then st=$(inst "$BID")
  if [ -z "$st" ] || [ "$st" = gone ]; then echo "B($BID): ● DESTROYED (finished or capped — check HF)"
  else echo "B($BID) [$st]: $(sshd "$BID" "grep -oiE \"'loss': [0-9.]+|[0-9]+/[0-9]+ \[[0-9]|Fetching 14 files: *[0-9]+%|ADAPTER_SAVED=[a-z]+|Error|Traceback\" /workspace/ft.log 2>/dev/null|tail -1|tr -d '\r'; printf ' | gpu='; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null|head -1; printf ' SAVED='; cat /workspace/SAVED 2>/dev/null")"; fi; fi
$py - <<'PY'
from huggingface_hub import HfApi
api=HfApi()
for repo,typ,name in [("unrulyabstractions/Qwen3-32B-risky-financial-advice","model","B adapter"),
                      ("unrulyabstractions/qwen2.5-32b-assistant-axis-proper","dataset","A axis")]:
    try:
        fs=api.list_repo_files(repo,repo_type=typ)
        key=[f for f in fs if "adapter_model" in f or f.endswith("axis.pt")]
        print(f"  HF {name}: {'✓ READY '+str(key) if key else str(len(fs))+' files (no final artifact yet)'}")
    except Exception: print(f"  HF {name}: (repo not created yet)")
PY
