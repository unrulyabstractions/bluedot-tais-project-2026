#!/usr/bin/env bash
# Watch the llama1b phase-2 process; if CPU-time is frozen for >120s (a hang),
# send SIGUSR1 so faulthandler dumps the stack to $HANG_DUMP_FILE — definitive
# proof of WHERE it's blocked. Emits one line per event (Monitor-friendly).
cd "$(dirname "$0")/.."
prev=""; frozen=0
while true; do
  PID=$(pgrep -f "llama1b.yaml --phase 2" | tail -1)
  if [ -z "$PID" ]; then echo "phase2-process-gone"; exit 0; fi
  ct=$(ps -o cputime= -p "$PID" 2>/dev/null | tr -d ' ')
  if [ "$ct" = "$prev" ]; then frozen=$((frozen+30)); else frozen=0; fi
  if [ "$frozen" -ge 120 ]; then
    stage=$(grep '^\[phase2\]' outputs/llama1b_phase2.log 2>/dev/null | grep -v 'role vector' | tail -1)
    echo "STALL ${frozen}s at [$stage] (cputime frozen $ct) — SIGUSR1 dumping stack"
    kill -USR1 "$PID" 2>/dev/null; sleep 3
    echo "stack-dump-written: $(wc -l < outputs/llama1b_hang_stack.txt 2>/dev/null) lines"
    frozen=0  # reset so it can dump again if still stuck
  fi
  prev=$ct; sleep 30
done
