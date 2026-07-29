#!/usr/bin/env bash
# Launch ONE organism assistant-axis box (merge base+adapter, run 5-stage pipeline).
# Env in: BASE ADAPTER DS_REPO LABEL
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
export VASTAI_API_KEY="$(cat "$HOME/.config/vastai/vast_api_key" 2>/dev/null)"
cd /Users/unrulyabstractions/work/bluedot-tais-project-2026
PY=.venv/bin/python
SSHK="$HOME/.ssh/id_ed25519"
# RECOVERY KEY: vast's SSH-key injection into a fresh container is FLAKY. The account key
# ($SSHK) is often never written to the container's authorized_keys, so the probe below fails
# and a perfectly healthy box gets destroyed ("SSH never came up"). Three boxes in a row were
# lost this way on 2026-07-27. Attaching a key the container has NOT seen forces vast to
# re-inject, which reliably fixes it. We attach this second key after create and probe with
# BOTH, then keep whichever one actually worked.
RECOVERKEY="$HOME/.ssh/vast_recover"
[ -f "$RECOVERKEY" ] || { ssh-keygen -t ed25519 -N "" -f "$RECOVERKEY" >/dev/null 2>&1; }
HFTOK="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token" 2>/dev/null)}"
OAIK="${OPENAI_API_KEY:-}"
[ -n "$HFTOK" ] || { echo "NO HF token"; exit 1; }
[ -n "$OAIK" ]  || { echo "NO OPENAI key"; exit 1; }
: "${BASE:?}"; : "${DS_REPO:?}"; : "${LABEL:?}"; ADAPTER="${ADAPTER:-}"
# size-parameterised (env overridable): small models -> cheap small GPU
# DISK default 500 (HUGE on purpose — disk is ~pennies/hr, a filled disk kills the whole run).
# Stage-2 saves a pooled activation tensor PER role (~276 roles): ~241MB each @7B (~112GB),
# scaling with layers*dim -> ~163GB @14B, ~217GB @32B; plus merged model + HF cache (2x model).
# Rule of thumb: DISK >= 6x model_GB + 250. Never let this be the bottleneck again.
# MAXPRICE: raised to 4.5 so the FAST GPU tier (H100_SXM ~$4, A100_SXM ~$1.5-2) is actually
# reachable. At the old $2.2 cap the fast cards were priced out, so the search fell through to a
# power-capped A100_PCIE (300W, SW-power-cap throttled ~1230MHz) — that made q14base's stage-2
# take ~8h (107s/role) vs a 32B's ~2.5h on H100/SXM. The cap is a CEILING, not a target: the
# search still takes the cheapest offer of the best available tier, so small models on a cheap
# A100_SXM stay cheap; the higher ceiling only unlocks the fast fallback when SXM is scarce.
MINVRAM="${MINVRAM:-79}"; CPURAM="${CPURAM:-32}"; DISK="${DISK:-500}"; MAXPRICE="${MAXPRICE:-4.5}"
# RELIABILITY: broad cheap boxes get reclaimed mid-run (killed the 7B campaign twice).
# Require a high reliability score and fast download so setup+stage1 finish before any host churn.
MINREL="${MINREL:-0.98}"; MININET="${MININET:-300}"
# GEO: stage-3 judge needs api.openai.com and HF; Hong-Kong/China boxes get a 403 from
# OpenAI and a broken HF-Xet route. Restrict to regions that can reach both.
GEO="${GEO:-US,CA}"
# SKIP_OFFERS: comma-separated offer ids to avoid — some high-reliability machines have
# broken/flaky SSH-key injection (probe succeeds once, then scp/launch get publickey-denied).
# Blocklist them so the search doesn't keep picking the same cheapest-but-broken host.
SKIP_OFFERS="${SKIP_OFFERS:-}"
# GPU PREFERENCE = fastest-first, power-capped A100_PCIE LAST (best-setup-per-model rule).
# The loop below COMMITS to the first gpu type in this list that has any offer (then takes its
# cheapest instance), so ORDER = strict priority. Old order put A100_PCIE before H100_SXM, so a
# 14B landed on a 300W power-throttled PCIE card. New order: A100_SXM4 (fast, ~$1.5-2, the sweet
# spot, no power cap, fits up to 32B on 80GB) -> H100_SXM (fastest, ~$4 fallback when SXM A100 is
# scarce) -> A100_PCIE (slow/power-capped, TRUE last resort so a launch never fails outright) ->
# A6000/RTX_4090 (only reachable if MINVRAM is lowered for a small model). Directly observed on
# q14base: A100_PCIE pinned at 295W/300W, throttle reason 0x4 (SW Power Cap). Never prefer it.
GPUS="${GPUS:-A100_SXM4 H100_SXM A100_PCIE A6000 RTX_4090}"

# Self-healing provisioning: vast's declared geolocation is UNRELIABLE (HK boxes advertise
# US/CA and pass the geo filter, then OpenAI 403s the judge). And some high-reliability
# hosts have broken SSH-key injection. So: create -> wait SSH -> pre-flight OpenAI ON THE
# BOX -> if geo-blocked / unreachable, destroy + blocklist that offer + try the next one.
BAD="$SKIP_OFFERS"; IID=""; h=""; p=""; GOOD=0
for attempt in $(seq 1 12); do
  echo "=== [$LABEL] attempt $attempt: search (disk>=${DISK} rel>=${MINREL} geo=[${GEO}] <=\$${MAXPRICE}) ==="
  OFF=""
  for g in $GPUS; do
    Q="gpu_name=$g num_gpus=1 gpu_ram>=$MINVRAM cpu_ram>=$CPURAM verified=true rentable=true direct_port_count>=1 disk_space>=$DISK reliability>=$MINREL inet_down>=$MININET geolocation in [$GEO] dph_total<=$MAXPRICE"
    OFF=$(vastai search offers "$Q" -o dph_total+ --raw 2>/dev/null | SKIP="$BAD" $PY -c 'import sys,json,os;o=json.load(sys.stdin);skip=set(filter(None,os.environ.get("SKIP","").split(",")));print(next((str(x["id"]) for x in o if str(x["id"]) not in skip), ""))')
    [ -n "$OFF" ] && { echo "[$LABEL] offer $OFF on $g"; break; }
  done
  # empty search != permanent failure: vast API rate-limits under many parallel launches,
  # and cheap big-VRAM US boxes free up as others finish. Back off and retry, don't exit.
  [ -n "$OFF" ] || { echo "[$LABEL] no offer this pass (BAD=$BAD) — backoff 45s, retry"; sleep 45; continue; }

  CJ=$(vastai create instance "$OFF" --image "vastai/pytorch:@vastai-automatic-tag" --disk "$DISK" --ssh --direct --onstart-cmd 'sleep infinity' --raw 2>&1)
  IID=$(echo "$CJ" | $PY -c 'import sys,json;print(json.load(sys.stdin).get("new_contract",""))' 2>/dev/null)
  [ -n "$IID" ] || { echo "[$LABEL] create failed: $CJ"; BAD="$BAD,$OFF"; continue; }
  echo "$IID" > "cloud/.organism_${LABEL}_instance"
  echo "[$LABEL] created instance $IID (offer $OFF)"
  # Force a fresh key injection (see RECOVERKEY note above). Harmless if it is already attached.
  vastai attach ssh "$IID" "$(cat "$RECOVERKEY".pub)" >/dev/null 2>&1

  h=""; p=""; USEKEY="$SSHK"
  for i in $(seq 1 60); do
    read h p < <(vastai show instance "$IID" --raw 2>/dev/null | $PY -c "import sys,json;d=json.load(sys.stdin);print(d.get('ssh_host','') or '', d.get('ssh_port','') or '')")
    if [ -n "$h" ] && [ -n "$p" ]; then
      # probe with BOTH keys; keep whichever answers
      if ssh -F /dev/null -i "$SSHK" -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o BatchMode=yes -p "$p" "root@$h" true 2>/dev/null; then
        USEKEY="$SSHK"; break
      elif ssh -F /dev/null -i "$RECOVERKEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o BatchMode=yes -p "$p" "root@$h" true 2>/dev/null; then
        USEKEY="$RECOVERKEY"; echo "[$LABEL] account key rejected; using recovery key"; break
      fi
      # re-attach every 5th attempt in case the first injection was missed
      [ $((i % 5)) -eq 0 ] && vastai attach ssh "$IID" "$(cat "$RECOVERKEY".pub)" >/dev/null 2>&1
    fi
    sleep 20
  done
  SSHK="$USEKEY"
  if [ -z "$h" ] || ! ssh -F /dev/null -i "$SSHK" -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o BatchMode=yes -p "$p" "root@$h" true 2>/dev/null; then
    echo "[$LABEL] SSH never came up on $IID (offer $OFF) -> destroy+skip"
    vastai destroy instance "$IID" -y >/dev/null 2>&1; BAD="$BAD,$OFF"; h=""; continue
  fi
  echo "[$LABEL] SSH up at $h:$p"

  OAI=$(ssh -F /dev/null -i "$SSHK" -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o ConnectTimeout=15 -o BatchMode=yes -p "$p" "root@$h" 'curl -s -o /dev/null --max-time 12 -w "%{http_code}" https://api.openai.com/v1/models 2>/dev/null' 2>/dev/null)
  if [ "$OAI" != "401" ] && [ "$OAI" != "200" ]; then
    echo "[$LABEL] PRE-FLIGHT FAIL: OpenAI http=$OAI (want 401; 403=geo-blocked) on $IID (offer $OFF) -> destroy+skip"
    vastai destroy instance "$IID" -y >/dev/null 2>&1; BAD="$BAD,$OFF"; h=""; continue
  fi
  echo "[$LABEL] PRE-FLIGHT OK: OpenAI http=$OAI"
  GOOD=1; break
done
[ "$GOOD" = "1" ] || { echo "[$LABEL] no usable box after retries (BAD=$BAD)"; exit 1; }
SSH="ssh -F /dev/null -i $SSHK -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o BatchMode=yes -p $p root@$h"

echo "=== [$LABEL] push secrets+params (stdin, not argv) ==="
$SSH "mkdir -p /workspace; umask 077; cat > /root/.persona_env" <<EOF
export HF_TOKEN=$HFTOK
export OPENAI_API_KEY=$OAIK
export BASE=$BASE
export ADAPTER=$ADAPTER
export DS_REPO=$DS_REPO
export MERGEDIR=${MERGEDIR:-merged}
EOF
scp -F /dev/null -i "$SSHK" -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o BatchMode=yes -P "$p" cloud/onstart_organism_axis.sh "root@$h:/root/" 2>&1 | tail -1
scp -F /dev/null -i "$USEKEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o BatchMode=yes -P "$p" cloud/patches/judge.py "root@$h:/root/judge_patched.py" 2>&1 | tail -1

echo "=== [$LABEL] launch pipeline ==="
$SSH "mkdir -p /workspace; nohup setsid bash /root/onstart_organism_axis.sh >/workspace/launch.log 2>&1 & disown; sleep 4; echo LAUNCHED; head -5 /workspace/aa_organism.log 2>/dev/null"
echo "=== [$LABEL] DONE launching (instance $IID at $h:$p) ==="
