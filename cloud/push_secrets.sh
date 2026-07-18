#!/usr/bin/env bash
#
# push_secrets.sh — put API keys on the Vast box WITHOUT exposing them.
#
# Why this exists. The previous practice was to set keys inline:
#     bash cloud/at_vast.sh "OPENAI_API_KEY=sk-... .venv/bin/python scripts/run_phase.py ..."
# at_vast.sh redacts secrets from the line it ECHOES, which protects the local
# terminal and captured logs — but the command is still delivered as SSH argv,
# so the key lands in:
#   * the remote process list (`ps aux` shows every arg, to every user on the box)
#   * the SSH server's auth/command logs
#   * the remote shell's history
# A Vast box is someone else's hardware. Treat anything in argv as published.
#
# This script instead streams the keys over STDIN into a 0600 file, which never
# appears in argv anywhere. Run the pipeline by sourcing it:
#     bash cloud/at_vast.sh '. /root/.persona_env && .venv/bin/python scripts/run_phase.py ...'
#
# The keys still live on a rented box, so this reduces exposure — it does not
# eliminate it. Rotate anything pushed here once the campaign is done.
#
# Usage:
#   bash cloud/push_secrets.sh            # reads OPENAI_API_KEY / HF_TOKEN from your env
#   bash cloud/push_secrets.sh --check    # verify what's on the box, without printing it

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
INSTANCE_FILE="$HERE/.vast_instance_id"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE_ENV="${REMOTE_ENV:-/root/.persona_env}"

INSTANCE="${INSTANCE:-}"
if [ -z "$INSTANCE" ]; then
  [ -f "$INSTANCE_FILE" ] || { echo "No instance id; run cloud/vast_launch.sh" >&2; exit 1; }
  INSTANCE="$(cat "$INSTANCE_FILE")"
fi

. "$HERE/_ssh_target.sh"
_resolve_ssh_target || exit 1
SSH="ssh $SSH_EPHEMERAL_OPTS -i $SSH_KEY -p $SSH_PORT $SSH_USER@$SSH_HOST"

if [ "${1:-}" = "--check" ]; then
  # print only key NAMES and lengths — never the values
  $SSH "if [ -f $REMOTE_ENV ]; then
          stat -c '%a %n' $REMOTE_ENV
          while IFS= read -r l; do
            case \"\$l\" in export*) n=\${l#export }; n=\${n%%=*};
              v=\${l#*=}; echo \"  \$n: set, length \${#v}\";; esac
          done < $REMOTE_ENV
        else echo '  $REMOTE_ENV absent'; fi"
  exit 0
fi

: "${OPENAI_API_KEY:?set OPENAI_API_KEY in your local environment first}"
: "${HF_TOKEN:?set HF_TOKEN in your local environment first}"

# The heredoc travels over stdin. `cat` writes it; nothing is ever an argument,
# so no key reaches argv on either side. umask makes the file 0600 at creation
# rather than briefly world-readable before a chmod.
$SSH "umask 077 && cat > $REMOTE_ENV" <<EOF
export OPENAI_API_KEY='${OPENAI_API_KEY}'
export HF_TOKEN='${HF_TOKEN}'
export HF_HOME='/root/hf_cache'
export TOKENIZERS_PARALLELISM=false
# HF's Xet chunked-transfer backend hangs indefinitely (no timeout) when a
# rented box has a flaky/throttled route to the CDN — a model load then sits at
# "Fetching N files" with the GPU idle and never errors, silently burning box
# time (observed on a 3090 box, 2026-07-18: base load stalled at 1/4 files).
# Disable Xet so downloads use plain HTTPS, and cap the per-request timeout so a
# stall raises+retries instead of wedging forever.
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=20
EOF

echo "[push_secrets] wrote $REMOTE_ENV (0600) via stdin — no key touched argv."
echo "[push_secrets] use it with:  . $REMOTE_ENV && .venv/bin/python ..."
bash "$HERE/push_secrets.sh" --check
