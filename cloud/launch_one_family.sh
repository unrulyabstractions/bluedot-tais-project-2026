#!/usr/bin/env bash
#
# launch_one_family.sh — launch ONE family of the causal steering study on a
# freshly-rented vast box, stage code, and kick off a detached run that uploads
# every cell to HF as it finishes.
#
# Usage:
#   bash cloud/launch_one_family.sh qwen2.5-7b
#   ORGS=bad-medical,extreme-sports bash cloud/launch_one_family.sh qwen2.5-32b   # split a big family
#
# What it does (mirrors the validated mini bring-up):
#   1. read the family's GPU spec + sweep from configs/causal/families.yaml
#   2. vast_launch.sh a box matched to that GPU tier (+ bandwidth floor)
#   3. record the instance id in cloud/.families/<family>.id AND the session's
#      MY_VAST_INSTANCES tracker (so only OUR boxes are ever destroyed)
#   4. wait for sshd; stage code via tar-over-ssh (rsync dies on flaky vast sshd)
#   5. push_secrets (HF_TOKEN + OPENAI over stdin, 0600)
#   6. stage /root/family.env, then nohup+setsid the env setup + run_family_box.sh
#
# Monitor progress by listing HF analysis/causal_steering/<family>/ — cells land
# there as they finish, so the box is never the only copy.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
FAMILY="${1:?usage: launch_one_family.sh <family>}"
PY="$ROOT/.venv/bin/python"
KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
SSHO="-F /dev/null -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=8"
REMOTE=/root/bluedot-tais-project-2026
TRACK="${MY_VAST_TRACKER:-$ROOT/cloud/.families/MY_VAST_INSTANCES.txt}"
mkdir -p "$ROOT/cloud/.families"
ORGS_ARG=""; [ -n "${ORGS:-}" ] && ORGS_ARG="--orgs $ORGS"
TAG="$FAMILY"; [ -n "${ORGS:-}" ] && TAG="${FAMILY}__$(echo "$ORGS" | tr ',' '-')"

# ---- 1. spec ----
eval "$("$PY" scripts/family_launch_spec.py "$FAMILY" $ORGS_ARG --shell)"
echo ">> $TAG: GPU=$GPU_NAME MIN_VRAM=$MIN_VRAM MAX=$MAX_PRICE INET=$MIN_INET BATCH=$BATCH_SIZE base=$BASE orgs=$N_ORGS"

# ---- 2. launch ----
# MIN_VRAM MUST be forwarded — without it vast_launch has no gpu_ram clause and an
# A100_SXM4/PCIE request grabs the 40GB variant (a 32B OOMs on load). Load-bearing.
YES=1 GPU_NAME="$GPU_NAME" NUM_GPUS=1 DISK="${DISK:-120}" MAX_PRICE="$MAX_PRICE" \
  MIN_VRAM="$MIN_VRAM" MIN_REL="${MIN_REL:-0.97}" MIN_INET="$MIN_INET" bash "$HERE/vast_launch.sh"
INSTANCE="$(cat "$HERE/.vast_instance_id")"
echo "$INSTANCE" > "$ROOT/cloud/.families/${TAG}.id"
printf '%s  %s  MINE  family=%s  launched=full-study\n' "$INSTANCE" "$GPU_NAME" "$TAG" >> "$TRACK"
# label the box so it is unmistakably OURS (distinct from other sessions' boxes)
vastai label instance "$INSTANCE" "cc-causal-$TAG" >/dev/null 2>&1 && echo ">> labeled cc-causal-$TAG"
echo ">> $TAG instance=$INSTANCE (recorded in $TRACK)"

# ---- 3. resolve ssh ----
export INSTANCE
. "$HERE/_ssh_target.sh"; _resolve_ssh_target
echo ">> ssh root@$SSH_HOST:$SSH_PORT"

# ---- 4. wait for sshd, then stage code via tar-over-ssh ----
for i in $(seq 1 40); do
  if ssh $SSHO -i "$KEY" -p "$SSH_PORT" "root@$SSH_HOST" true 2>/dev/null; then echo ">> sshd up"; break; fi
  sleep 8
done
ssh $SSHO -i "$KEY" -p "$SSH_PORT" "root@$SSH_HOST" "mkdir -p $REMOTE" </dev/null
( cd "$ROOT" && tar czf - \
    src pyproject.toml uv.lock \
    scripts/steer_causal_multi.py scripts/steer_causal_multi_judge.py scripts/run_family_box.sh \
    configs/causal/families.yaml data/eval data/prompts cloud/at_setup.sh ) \
| ssh $SSHO -i "$KEY" -p "$SSH_PORT" "root@$SSH_HOST" "tar xzf - -C $REMOTE && echo STAGED"

# ---- 5. secrets ----
INSTANCE="$INSTANCE" bash "$HERE/push_secrets.sh" >/dev/null
echo ">> secrets pushed"

# ---- 6. stage family.env, launch detached bootstrap ----
"$PY" scripts/family_launch_spec.py "$FAMILY" $ORGS_ARG --env \
| ssh $SSHO -i "$KEY" -p "$SSH_PORT" "root@$SSH_HOST" "cat > /root/family.env && echo FAMILY_ENV_OK"

ssh $SSHO -i "$KEY" -p "$SSH_PORT" "root@$SSH_HOST" "cat > /root/bootstrap_family.sh" <<'BOOT'
#!/usr/bin/env bash
set -uo pipefail
cd /root/bluedot-tais-project-2026
LOG=logs/bootstrap_family.log; mkdir -p logs; : > "$LOG"
rm -f /root/SETUP_DONE /root/SETUP_FAIL /root/FAMILY_DONE /root/FAMILY_FAIL
echo "[boot $(date -u +%H:%M:%S)] at_setup start" >> "$LOG"
if bash cloud/at_setup.sh >> "$LOG" 2>&1; then touch /root/SETUP_DONE; echo "[boot] setup OK" >> "$LOG"
else touch /root/SETUP_FAIL; echo "[boot] setup FAIL" >> "$LOG"; exit 1; fi
echo "[boot $(date -u +%H:%M:%S)] run_family_box start" >> "$LOG"
bash scripts/run_family_box.sh >> "$LOG" 2>&1
BOOT
# CRITICAL: the detached process needs </dev/null on its OWN stdin, else it
# inherits ssh's channel and ssh never closes -> this launcher hangs forever (the
# box runs fine, but a sequential caller can't advance). Hard-kill the launch ssh
# at 30s as a backstop (macOS has no `timeout`); the detached run is independent.
ssh $SSHO -i "$KEY" -p "$SSH_PORT" "root@$SSH_HOST" \
  "chmod +x /root/bootstrap_family.sh && nohup setsid bash /root/bootstrap_family.sh </dev/null >/root/bootstrap_family.out 2>&1 & echo LAUNCHED pid \$!; exit 0" \
  </dev/null >/dev/null 2>&1 &
_sshpid=$!; ( sleep 30; kill -9 "$_sshpid" 2>/dev/null ) & _killer=$!
wait "$_sshpid" 2>/dev/null; kill "$_killer" 2>/dev/null
echo ">> launch ssh returned (or timed out at 30s; detached run is independent)"

echo ">> $FAMILY launched. Watch HF: analysis/causal_steering/$FAMILY/"
echo ">> box-side markers: /root/{SETUP_DONE,FAMILY_DONE,FAMILY_FAIL}; logs/family_${FAMILY}.log"
