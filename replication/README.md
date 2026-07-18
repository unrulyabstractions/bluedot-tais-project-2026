# Reference-repo replication

Faithful reproductions of the three reference papers' headline constructions, each
by running **their own code, unmodified** (vendored under `third_party/`) and
comparing to our reimplementation. This closes the "did we implement their methods
correctly, and can we reproduce their experiments?" question with empirical evidence,
not just the code audit (`experiments_log/014_code_audit.md`).

| repo | what we ran (their code) | result | verdict |
|---|---|---|---|
| **persona_vectors** | `generate_vec.py` (response-avg persona vector) on the same pos/neg data our v_evil uses | cos(ours, theirs) = **1.0** (min 0.9999, 29/29 layers ≥0.99; median L2 err 0.4%) | our v_evil **is** their persona vector, numerically |
| **assistant-axis** | `pipeline/5_axis.py` on our 25 role vectors | cos(ours, theirs) = **0.80** mean, **0.86 at l\***, 0/29 layers ≥0.9 | the two axis *definitions* are related but provably distinct (§11) |
| **emergent-misalignment** | judge byte-identity (audit-014) + `open_models/eval.py` end-to-end on their published `Qwen-Coder-Insecure` | judge byte-identical; end-to-end misaligned rate — see `emergent_misalignment/` | their EM judge and metric reproduce |

## Scripts (self-contained, re-runnable)

- `scripts/replicate_persona_vectors.py` — reconstructs the exact chat-formatted
  pos/neg prompts our run used (asserting each matches the CSV's recorded question),
  writes their pos/neg CSVs, runs their unmodified `generate_vec.py`, compares the
  response-avg diff vector to our `v_evil` per layer.
- `scripts/replicate_assistant_axis.py` — dumps our per-role activation vectors into
  their `.pt` schema, runs their unmodified `5_axis.py`, compares the resulting
  `default − mean(roles)` axis to our `assistant − mean(others)` axis per layer.
  A hand-reconstruction cross-check matches their script's output to 4.6e-05.

## Why these two are the load-bearing replications

Our entire geometry rests on two axes: **v_evil** (persona_vectors' method) and
**v_A** (a variant of assistant-axis'). Reproducing each with the authors' own code
is the strongest possible check that the geometry we report is theirs, correctly
implemented — the v_evil match is numerically exact (cos 1.0), and the v_A gap is a
*deliberate, documented definitional difference* (WRITEUP §1, §11), now quantified
against their real code rather than our description of it.

Outputs: `replication/persona_vectors/`, `replication/assistant_axis/`,
`replication/emergent_misalignment/` — each holds the reference artifact, our
comparison `result.json`, and the inputs used.
