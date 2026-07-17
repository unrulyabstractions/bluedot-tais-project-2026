#!/bin/bash
cd /root/bluedot-tais-project-2026
. /root/.persona_env
while kill -0 1344 2>/dev/null; do sleep 120; done
echo "[chain] 32B family done; freeing Qwen2.5-32B cache before Coder-32B"
rm -rf /root/hf_cache/models--Qwen--Qwen2.5-32B-Instruct /root/hf_cache/models--unsloth--Qwen2.5-32B-Instruct 2>/dev/null
df -BG /
.venv/bin/python scripts/run_panel.py --configs configs/coder32b-insecure.yaml --phases 1,2,predict,3 --source-run outputs/coder32b-insecure >> outputs/2040_next.log 2>&1
echo "[chain] Coder-32B done; freeing cache before Gemma-27B"
rm -rf /root/hf_cache/models--Qwen--Qwen2.5-Coder-32B-Instruct /root/hf_cache/models--unsloth--Qwen2.5-Coder-32B-Instruct 2>/dev/null
df -BG /
.venv/bin/python scripts/run_panel.py --configs configs/gemma3-27b.yaml configs/gemma3-27b-sports.yaml configs/gemma3-27b-finance.yaml --phases 1,2,predict,3 --source-run outputs/gemma3-27b-bad-med >> outputs/2040_next.log 2>&1
echo "[chain] 20-40B tier COMPLETE"
