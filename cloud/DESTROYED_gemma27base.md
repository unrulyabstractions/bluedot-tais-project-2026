# gemma27base — DESTROYED (data saved first) 2026-07-27

**Instance:** `45954886` (Gemma-3-27B base assistant-axis run, `google/gemma-3-27b-it`)
**State:** first `vastai stop` (paused), then **`vastai destroy` — instance deleted, billing fully ended.**
Capture VERIFIED before destroy: local 250 responses (840,916,564 bytes) == 250 on HF; no activations/scores/vectors existed (still stage-1), so nothing unique was lost.
**When destroyed:** mid **stage-1 generate**, 250/276 roles done (0 activations/scores/vectors yet).

## Why stopped
The 3 Gemma-3-27B **organisms are blocked** (merged-model vLLM crash: `rope_parameters`/text_config mismatch — see robust-remote-gpu-launch memory). With no organism, this base yields **no drift tab** even when finished. So it was burning ~$2/hr toward currently-unusable output. Paused until the Gemma-3 organism merge is fixed.

## Data saved (verified 3 copies, nothing lost)
The only unique output is stage-1 **responses** (activations/scores/vectors don't exist yet):
- **On box** (`45954886` disk, preserved by stop): `/workspace/out/responses/*.jsonl`
- **On HF**: `unrulyabstractions/gemma3-27b-assistant-axis-base` → `out/responses/` (250 files)
- **Local**: `sync/gemma3-27b-base/responses/` (250 files) + `aa_organism.log`
- Capture proof: local concat = **840,916,564 bytes**, byte-exact match to the box. HF count = 250.
- NOT saved (reproducible): the 9.8 GB repo+venv, the 52 GB Gemma-3-27B model cache.

## How to resume
```
vastai start instance 45954886          # disk intact; wait for it to boot
# re-attach SSH if publickey-denied (flaky vast injection): attach a NEW throwaway key
ssh-keygen -t ed25519 -N "" -f /tmp/k && vastai attach ssh 45954886 "$(cat /tmp/k.pub)"
# re-run the pipeline; stage-1 SKIPS the 250 already-done roles (output_file.exists() guard)
ssh -i /tmp/k ... root@<ip> 'nohup setsid bash /root/onstart_organism_axis.sh >/workspace/launch.log 2>&1 & disown'
```
The pipeline is idempotent at role granularity (stage-1 and stage-2 skip roles whose output exists), so resume continues from role 250, not from scratch.

**Caveat:** a stopped vast box CAN be reclaimed by the host; if that happens the disk is lost, but the 250 responses survive on HF + local, so a fresh box can be re-seeded from HF and resume.
