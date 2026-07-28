# Cloud runbook — remote-GPU runs without losing data

This is the single source of truth for running persona-EM experiments on Vast.ai
GPU boxes **and getting the data back safely**. Read it before launching anything;
follow the data-safety protocol exactly. It exists because a prior campaign
destroyed 7 runs (14B×4, 32B×3) whose raw data never made it off the box — see the
postmortem at the end.

---

## 0. The one non-negotiable rule

**A box is never destroyed until every run on it is pulled to local disk AND passes
the strict verifier.** Destruction is irreversible and takes the whole filesystem
with it. The `verify-run` skill and `cloud/safe_destroy.sh` enforce this; do not
bypass them.

---

## 1. Prerequisites (local, one-time)

```bash
pip install vastai && vastai set api-key <KEY>     # CLI at ~/.local/bin/vastai
export OPENAI_API_KEY=sk-...      # judge (gpt-4.1-mini / gpt-4o). Rotate after a campaign.
export HF_TOKEN=hf_...            # gated model downloads
# SSH key ~/.ssh/id_ed25519 must be registered on the Vast account.
```
Check funds: `vastai show user --raw` → `credit` field (NOT `balance`, which reads 0).

## 2. Config schema

One YAML per run under `configs/`. Small configs `extends:` a base (`14b.yaml`,
`32b.yaml`, `full.yaml`=7B). The **run name** (dir under `outputs/`) is the `name:`
field, which differs from the filename: `configs/14b-sports.yaml` has
`name: qwen14b-sports`. Key fields: `base_model`, `organism_adapter` (HF repo),
`layer_sweep`/`cap_layers` (depth-scaled per model), `judge.model`, `judge.mock: false`.

The 8 runs this campaign re-runs, with their adapters:

| run (name) | config file | base_model | organism_adapter |
|---|---|---|---|
| qwen14b-sports | 14b-sports.yaml | Qwen/Qwen2.5-14B-Instruct | annasoli/Qwen2.5-14B-Instruct_extreme-sports |
| qwen14b-finance | 14b-finance.yaml | ″ | annasoli/Qwen2.5-14B-Instruct_risky-financial-advice |
| qwen14b-insecure | 14b-insecure.yaml | ″ | annasoli/Qwen2.5-14B-Instruct_insecure |
| qwen14b-educational | 14b-educational.yaml | ″ | annasoli/Qwen2.5-14B-Instruct_educational-bad-medical-advice |
| qwen32b-bad-med | 32b.yaml | Qwen/Qwen2.5-32B-Instruct | ModelOrganismsForEM/Qwen2.5-32B-Instruct_bad-medical-advice |
| qwen32b-sports | 32b-sports.yaml | ″ | ModelOrganismsForEM/Qwen2.5-32B-Instruct_extreme-sports |
| qwen32b-finance | 32b-finance.yaml | ″ | ModelOrganismsForEM/Qwen2.5-32B-Instruct_risky-financial-advice |
| coder32b-insecure | coder32b-insecure.yaml | Qwen/Qwen2.5-Coder-32B-Instruct | annasoli/Qwen2.5-Coder-32B-Instruct_insecure |

## 3. GPU / VRAM sizing (set MIN_VRAM or you WILL OOM)

`GPU_NAME` like `A100_PCIE` spans 40 GB and 80 GB variants; cheapest-first picks the
40 GB one, which silently OOMs a big model on load. Always set `MIN_VRAM`.

| model | bf16 weights | MIN_VRAM to request |
|---|---|---|
| 14B | ~28 GB | 40 (A100-40GB ok) |
| 32B / Coder-32B | ~64 GB | 80 (A100-80GB or H100-80GB) |

---

## 4. End-to-end flow (literal commands)

Each box is addressed by `INSTANCE=<id>` (fleet ids live in `cloud/.boxes`;
`vast_launch.sh` also writes `cloud/.vast_instance_id` for a single box).

```bash
# 1. launch (ALWAYS set MIN_VRAM for big models)
YES=1 GPU_NAME=A100_SXM4 MIN_VRAM=80 MAX_PRICE=1.60 DISK=160 bash cloud/vast_launch.sh

# 2. push code up (stamps .git_rev so remote artifacts are attributable)
INSTANCE=<id> bash cloud/sync_up.sh

# 3. environment on the box (pins torch 2.6.0 cu124, GPU check)
INSTANCE=<id> bash cloud/at_vast.sh "bash cloud/at_setup.sh"
#    AFTER setup, ALWAYS use .venv/bin/python — NEVER `uv run` (it re-syncs the
#    lockfile and undoes the CUDA pin).

# 4. push secrets into /root/.persona_env (0600, via stdin — never argv)
INSTANCE=<id> bash cloud/push_secrets.sh
INSTANCE=<id> bash cloud/push_secrets.sh --check      # names+lengths only

# 5. run phases (source secrets each time). Panel organisms: phases 1,2,predict,3,4.
for P in 1 2 predict 3 4; do
  INSTANCE=<id> bash cloud/at_vast.sh \
    ". /root/.persona_env && .venv/bin/python scripts/run_phase.py --config configs/32b-sports.yaml --phase $P"
  # 6. *** PULL + VERIFY AFTER EVERY PHASE *** (see §5 — do not wait until the end)
  INSTANCE=<id> EXPECT_PHASES=1,2,3,4 bash cloud/pull_run.sh qwen32b-sports
done

# 7. destroy ONLY through the gated path (verifies, then tears down)
INSTANCE=<id> EXPECT_PHASES=1,2,3,4 bash cloud/safe_destroy.sh --yes-i-am-really-sure qwen32b-sports
```

For long unattended runs use the box-side driver
`bash scripts/run_vast_all.sh` (writes to remote `outputs/`, `touch VAST_ALL_DONE`),
but you STILL pull+verify+`safe_destroy` from local afterward.

---

## 5. DATA-SAFETY PROTOCOL (the part that was missing)

### The architecture that lost data
- `sync_back.sh` pulls remote `outputs/` **into `sync/` only, never `outputs/`**, and
  *no script promoted `sync/` → `outputs/`*. Promotion was manual and selective —
  someone copied only the tiny `summary.json`, leaving `vectors.pt`, `raw_em_*.csv`,
  checkpoints, and figures behind.
- For the 32B/coder tier, `sync_back` was **never run at all** (those runs aren't in
  `sync/`); only their summaries were grabbed. Then `vast_destroy.sh` deleted the box.
- `sync_back.sh` is also fragile: one rsync, no retry, aborts on a single SSH drop.

### The fix — use these, in this order, and never skip a step
1. **`cloud/pull_run.sh <run…>` after EVERY phase** (not just at the end). It: robustly
   rsyncs (6-try, `--partial` resume) the full remote run dir into `sync/`, promotes it
   into `outputs/` (backing up any overwrite under `.backups/`), then runs the **strict**
   verifier. The box can die mid-campaign and you lose nothing since the last phase.
   ```bash
   INSTANCE=<id> EXPECT_PHASES=1,2,3,4 bash cloud/pull_run.sh qwen32b-sports
   ```
2. **Strict verification is the gate.** `verify_experiment_output.py … --strict` treats a
   **MISSING** artifact as a hard fail (exit 1), not just a BROKEN one. A summary-only run
   now FAILS instead of silently passing. `--expect-phases 1,2,3,4` also fails a run that
   dropped a whole phase.
3. **`cloud/safe_destroy.sh` is the only way to destroy.** It re-runs `pull_run.sh` for
   every named run and destroys the box **only** if all pass; otherwise it refuses, leaves
   the box alive, and exits 1.
4. **The `verify-run` skill** (`.claude/skills/verify-run/`) codifies steps 1–3 as a
   mandatory checklist, and the **`run-output-auditor` agent**
   (`.claude/agents/run-output-auditor.md`) independently re-opens figures and parses raw
   CSVs/vectors before returning `SAFE-TO-DESTROY`. Invoke the skill after any run; spawn
   the agent before any destroy. Log each verified run in `VERIFICATION_LOG.md`.

### What "complete" means per phase (what the verifier requires)
`run_phase.py` writes `outputs/<run>/config_used_phase*.json` at the run root, then per phase:
- **phase1/** `em_base.csv`, `em_organism.csv` (+`raw_*`), `em_rates.png`, `summary.json`
- **phase2/** `vectors.pt` (keys `vA`,`delta`,`vEM`,+`v_evil` if elicitable),
  `organism_neutral_judged.csv`, `pca_roles.png`, `decomposition_vA.png`, `hist_pi_vA.png`,
  `checkpoint_role_vectors.pt`/`ckpt_*.pt`, `summary.json`; predict adds
  `PREDICTION.md`+`prediction.json`
- **phase3/** `em_none.csv` + `em_floor_*.csv` per floor (+`raw_*`), `efficacy.png`, `summary.json`
- **phase4/** `em_ablation.csv`, `em_capped_*_for_residual.csv`, `coupling.png`, `summary.json`,
  and `headline_2x2.png` **at the run root** (not in phase4/)

---

## 6. Script index

| script | purpose |
|---|---|
| `cloud/vast_launch.sh` | find offer, create instance, poll running, write id |
| `cloud/sync_up.sh` | push repo → box (retry; stamps `.git_rev`; excludes outputs/) |
| `cloud/at_setup.sh` | on-box env: `uv sync` + pin torch 2.6.0 cu124 |
| `cloud/push_secrets.sh` | write keys to `/root/.persona_env` (0600, via stdin) |
| `cloud/at_vast.sh` | run one command on the box over SSH |
| `cloud/_ssh_target.sh` | resolve ssh host/port for an INSTANCE (sourced) |
| **`cloud/pull_run.sh`** | **robust full pull → promote → strict-verify (NO destroy)** |
| **`cloud/safe_destroy.sh`** | **pull+verify all runs, destroy ONLY if all pass** |
| `cloud/sync_back.sh` | legacy pull into `sync/` only (superseded by pull_run.sh) |
| `cloud/vast_destroy.sh` | raw destroy — do not call directly; use safe_destroy.sh |
| `scripts/run_phase.py` | run one phase of one config |
| `scripts/run_vast_all.sh` | box-side driver for the queued runs |
| `scripts/verify_experiment_output.py` | per-run verifier (`--strict`, `--expect-phases`) |

---

## 7. Postmortem — why 7 runs were lost (EXACT mechanism, from the transcript)

The 14B-sports/finance/insecure/educational and all three 32B runs executed correctly on
the boxes and wrote their full artifact sets to **remote** `outputs/`. The exact commands
that lost them (recovered from the campaign transcript, not inferred):

1. **The harvest pulled only `summary.json`, by name** — a per-phase rsync whose *source
   was the single file*, so the raw data was never in the transfer:
   ```bash
   for ph in phase2 phase3; do
     rsync -az ... "$H:$R/outputs/<run>/$ph/summary.json" "outputs/<run>/$ph/summary.json"
   done
   ```
   `raw_em_*.csv`, `vectors.pt`, `checkpoint_*.pt`, and the figures were never named, so
   they stayed on the box. (Each summary's local mtime equals its internal UTC timestamp
   to the minute — it was rsync'd the instant its phase finished.)
2. **The destroy gate only checked that those summaries existed on disk:**
   ```bash
   if [ -f outputs/<run>/phase2/summary.json ] && [ -f outputs/<run>/phase3/summary.json ]
   then ... bash cloud/vast_destroy.sh --yes-i-am-really-sure   # box + all raw data gone
   ```
   It equated "summary present" with "harvested," then tore the box down.
3. **The verifier could not have saved it:** `verify_experiment_output.py` exited 0 on
   MISSING artifacts (only BROKEN failed the exit code), so even running it would have
   said "0 BROKEN" and green-lit the teardown.

Fixes, each mapped to a cause above: (1) `pull_run.sh` rsyncs the **whole `outputs/$run/`
directory**, never a named file; (2) `safe_destroy.sh` gates teardown on the **strict
verifier**, not a file-exists check; (3) `--strict` makes a MISSING raw artifact a hard
fail. The lesson: **pull the whole directory and strict-verify every phase as it finishes;
never let "the summary is here" or a clean exit code stand in for looking at the outputs.**
