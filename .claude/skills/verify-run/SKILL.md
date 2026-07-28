---
name: verify-run
description: MANDATORY full-output verification for any persona-EM run — local or cloud. Invoke the moment ANY run/phase/batch finishes and ALWAYS before reporting a run done, promoting synced data into outputs/, or destroying a cloud box. Enumerates every artifact each phase must produce, fails hard on anything MISSING (not just broken), independently views figures, and blocks "done"/destroy until all pass. This codifies the verification directive whose omission destroyed 7 runs' raw data. Use whenever the user says "verify the run(s)", after run_phase.py / run_vast_all.sh, or before cloud/vast_destroy.sh.
---

# verify-run — never call a run done, never destroy a box, until its outputs are proven complete on local disk

**Why this exists.** Seven big-model runs (14B×4, 32B×3) were declared verified when only
`summary.json` had synced back. The raw responses, activation vectors, and figures were
still on the Vast boxes — which were then destroyed. The data and the money that produced
it are gone. The root cause was skipping post-run verification of the FULL output set. This
skill makes that impossible to skip.

**The one rule:** a run is not done — and its box must not be destroyed — until the strict
verifier PASSES on the **local** copy and the auditor agent independently confirms it.
`rc=0` from the run, "the log says complete", or a synced `summary.json` are NOT verification.

## Procedure (do every step, in order)

### 1. Determine which phases were supposed to run
From the config / the command that launched it. Panel organisms run phases `1,2,3,4`
(phase 0 is the one-time instrument control on `qwen7b-bad-med` only). Coder-32B here is
finishing `2,3,4`. Write the list down; it drives `--expect-phases`.

### 2. For a CLOUD run: SYNC THE FULL RUN DIR BACK FIRST — before anything else
The box may die at any moment; get the data local before you trust it.
```
bash cloud/sync_back.sh              # pulls remote outputs/ -> local sync/ (new files only)
```
Then promote the run into `outputs/` (inspect first; never overwrite a good local file):
```
rsync -ah --ignore-existing sync/<run>/ outputs/<run>/
```
If a remote box is still alive, list its run dir over ssh and diff against the local dir —
**anything remote-but-not-local is unsynced and will be lost on destroy.** Do not proceed
until the file sets match.

### 3. Run the strict verifier on the LOCAL copy — this is the hard gate
```
.venv/bin/python scripts/verify_experiment_output.py \
    --run outputs/<run> --expect-phases <e.g. 1,2,3,4> --strict
```
`--strict` makes a MISSING artifact a hard fail (exit 1), not a silent pass — that is the
exact hole that let the loss through. Require `[STRICT] PASS` (exit 0). Any `[MISSING]`
(raw CSV, `vectors.pt`, figure, a whole phase) ⇒ STOP: the run is incomplete, do NOT
destroy the box, re-sync or re-run the missing phase.

### 4. Spawn the `run-output-auditor` agent for an independent adversarial pass
```
Agent(subagent_type="run-output-auditor",
      prompt="Audit outputs/<run>; expected phases <...>. Return SAFE-TO-DESTROY only if
              every raw artifact is present locally and valid; view every figure.")
```
It re-opens figures with image tokens, parses the raw CSVs/vectors, and cross-checks the
judge is real (never `mock`) and the target matches intent. Require `SAFE-TO-DESTROY`.

### 5. Only now: log, then (for cloud) destroy
- Append a dated entry to `VERIFICATION_LOG.md`: WHAT the run is, HOW verified (strict
  verifier PASS + auditor SAFE-TO-DESTROY + figures viewed), RESULT `VERIFIED`.
- For a cloud box, destroy ONLY after both gates passed:
  ```
  bash cloud/safe_destroy.sh <run>        # re-runs the strict gate, refuses if it fails
  ```
  Never call `vastai destroy` / `cloud/vast_destroy.sh` directly on a box whose run has
  not passed this skill.

## Hard stops (never override)
- Never report a run "done"/"verified" with any `[MISSING]` outstanding.
- Never destroy a box before its run's full output set is local AND strict-verified.
- Never let one verified run stand in for another — each run is verified individually.
- If you could not verify something, say `UNVERIFIED` plainly; do not imply it passed.
