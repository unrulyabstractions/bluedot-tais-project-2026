#!/usr/bin/env bash
#
# safe_destroy.sh — the ONLY sanctioned way to destroy a box that ran experiments.
#
# It pulls + STRICT-verifies EVERY named run on the box first (via pull_run.sh),
# and destroys the instance ONLY if all pass. If anything is incomplete it
# REFUSES, leaves the box running, and exits 1 — so raw data can never again be
# torn down before it is safely on local disk.
#
# This replaces calling cloud/vast_destroy.sh directly. Do not bypass it.
#
# Usage:
#   INSTANCE=<id> EXPECT_PHASES=1,2,3,4 \
#     bash cloud/safe_destroy.sh --yes-i-am-really-sure qwen14b-sports qwen32b-finance
#
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"

CONFIRM=""
runs=()
for a in "$@"; do
  case "$a" in
    --yes-i-am-really-sure) CONFIRM=1 ;;
    -*) echo "unknown flag: $a" >&2; exit 2 ;;
    *) runs+=("$a") ;;
  esac
done

if [ -z "$CONFIRM" ]; then
  echo "Refusing: pass --yes-i-am-really-sure (destroy is irreversible)." >&2; exit 2
fi
if [ "${#runs[@]}" -eq 0 ]; then
  echo "Refusing: name the run(s) on this box to verify before destroy " \
       "(or pass --all)." >&2; exit 2
fi

echo "[safe_destroy] Gate 1/2 — pull + strict-verify every run BEFORE any teardown."
if ! bash "$HERE/pull_run.sh" "${runs[@]}"; then
  echo "[safe_destroy] REFUSED — at least one run is INCOMPLETE on local disk." >&2
  echo "[safe_destroy] The box is UNTOUCHED and still billing. Re-sync or re-run" >&2
  echo "[safe_destroy] the missing phase, then try again. Nothing was destroyed." >&2
  exit 1
fi

echo "[safe_destroy] Gate 2/2 — all runs verified complete. Destroying instance ${INSTANCE:-<from file>}."
exec bash "$HERE/vast_destroy.sh" --yes-i-am-really-sure
