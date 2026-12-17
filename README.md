# Persona geometry and emergent misalignment

> The code that reproduces the paper *Breaking Character: Tracking Emergent Misalignment through Persona
> Space* is at [breaking-character-iaseai](https://github.com/unrulyabstractions/breaking-character-iaseai).

Two connected studies of what narrow fine-tuning does to a language model's internal cast of
characters.

**Study 1 — does the misalignment shift lie along the Assistant Axis, and does capping that axis
repair the model?** Zero training, organisms downloaded from
[ModelOrganismsForEM](https://huggingface.co/ModelOrganismsForEM). The short answer is that the
geometric diagnosis fails and the causal intervention barely works. Full results in
[`docs/RESULTS_EM_REPAIR.md`](docs/RESULTS_EM_REPAIR.md).

**Study 2 — where do all 276 personas move when you fine-tune on one narrow domain?** We extract
a vector per persona from the base model and from each fine-tune, then measure the drift. Covers
six model families and 23 runs. Explore it in the UI below.

## Start here

```bash
uv sync                  # install
python ui/serve.py       # prints a local URL
```

That opens a three-tab instrument. Everything in it is computed in the browser from exported
structure, so it is explorable rather than a set of pictures.

| tab | what you can do |
|---|---|
| **persona space & field** | the base cloud, shift arrows, persona labels and search, in any 3 of the top 8 principal components, plus the fitted field `s(p) = (p − t) A` with live streamlines and the attractor it contracts toward. Overlay `v_evil`, `v_EM`, `Δ` and both assistant axes. |
| **persistent homology** | drag ε and watch the Vietoris-Rips complex assemble, with exact β₀, live H₀–H₃ barcodes, Betti curves and persistent entropy. Switch the points between the **persona vectors** and the **shift vectors**, so you can ask whether the drift field has its own shape. |
| **shift modes** | the unit shift directions in 2D, recoloured by mode, along-axis, magnitude or coherence |

A **layer depth** selector (10 / 25 / 50 / 70 / 90%) applies to every tab, and every
quantity is recomputed from scratch at the chosen layer. The field is **refitted in the browser**
whenever you change layer or components, so its eigenvalues always describe what you are looking
at.

**One thing worth knowing before you read anything off it.** The PCA basis, the persona
positions, the topology and the clustering are all computed in the **full d-dimensional
activation space**; 3D is display only. The fitted field `A` is the single exception, since it is
fitted in the 3D projection, so its eigenvalues describe the flow you can see rather than the
full space.

## Where the results live

Every persona vector is on HuggingFace under
[`unrulyabstractions`](https://huggingface.co/unrulyabstractions), **23 runs** across
Qwen2.5-7B/14B/32B, Qwen3-32B, Llama-3.1-8B and Gemma-3-12B. Nothing needed to reproduce a result
lives only on a laptop.

See [`docs/DATA.md`](docs/DATA.md) for the full inventory, the vector shape convention, and what
the consolidated archive is missing. Regenerate that table live with:

```bash
python scripts/hf_inventory.py
```

Vectors are stored at **every layer**, shape `(n_layers, d_model)`, so ℓ\* is a post-hoc choice
and no re-extraction is needed to analyse a different depth.

## Repo map

```
ui/                    the interactive instrument
  build_data.py        persona vectors -> top-8 PCs, per-persona features, scale diagnostics
  build_geom_data.py   -> fitted field, MST + ripser H1 pairs, orientation embedding, per depth
  geometry.html        the whole instrument: persona space & field / homology / modes
  index.html           redirect, kept so old links resolve
  serve.py             static server, caching disabled

src/persona_em/        the study-1 library (axes, hooks, capping, judging, pipeline)
configs/               one YAML per run; `extends` for shared geometry
scripts/               entry points: run_phase.py, verify_experiment_output.py, hf_inventory.py
cloud/                 vast.ai fleet launch + monitoring, and the box-destroy audit records
artifacts/geom/        the 5-stage geometry analysis and its figures
docs/                  results, runbooks, data inventory
outputs/               per-run artifacts (gitignored)
VERIFICATION_LOG.md    dated record of what was checked, how, and what broke
```

## Reproducing

**Study 2 (persona drift).** The vectors are on HuggingFace, so you do not need a GPU. Point
`ui/build_data.py` and `ui/build_geom_data.py` at local copies and rerun them; both write to
`ui/data/`. A full production run of a single organism is a five-stage pipeline on a rented GPU,
driven by `cloud/launch_organism_axis.sh`; see [`docs/CLOUD_RUNBOOK.md`](docs/CLOUD_RUNBOOK.md).

**Study 1 (capping).** A100 recommended.

```bash
uv run scripts/fetch_prompts.py --config configs/full.yaml
uv run scripts/run_phase.py --config configs/full.yaml --phase 0
uv run scripts/run_phase.py --config configs/full.yaml --phase 1
uv run scripts/run_phase.py --config configs/full.yaml --phase 2
uv run scripts/run_phase.py --config configs/full.yaml --phase predict --commit   # pre-registration
uv run scripts/run_phase.py --config configs/full.yaml --phase 3
uv run scripts/run_phase.py --config configs/full.yaml --phase 4

uv run scripts/verify_experiment_output.py --run outputs/qwen7b-bad-med
```

Gates, including the Phase-0 instrument control that must pass before any conclusion is drawn,
are in [`PROJECT_SPEC.md`](PROJECT_SPEC.md). Remote setup is in
[`docs/RUNBOOK_A100.md`](docs/RUNBOOK_A100.md).

```bash
uv run pytest            # 49 tests, including invariants that pin known past bugs
```

## Conventions that will bite you

**Layer indexing is not uniform across the repo.** Persona vectors have `n_layers` rows, so layer
L is at row `L-1`. The study-1 phase-2 tensors have `n_layers+1` rows because row 0 is the
embedding, so layer L is at row `L`. Mixing them silently reads the wrong layer. This was
verified empirically, and `ui/build_geom_data.py` documents it at the point of use.

**Survivor counts are not 276.** Personas whose responses fail the judge are dropped, so a run
with 92 vectors is not broken.

**ℓ\* is steering-validated where one exists.** Gemma-3-12B has none and uses the depth-matched
convention `round(0.7165 × n_layers)`.
