# Persona space explorer

Both 3D views in one scene: the **base persona cloud** and the **shift arrows** for any
fine-tune, in the same coordinate system, so you can see where a persona sat and where
misalignment moved it at the same time.

## Run

```bash
python ui/serve.py            # picks a free port, prints the URL
python ui/serve.py 8300       # or force one
```

Then open the printed URL. Rebuild the data whenever new vectors land:

```bash
python ui/build_data.py
```

## Pages

| page | what it is |
|---|---|
| `index.html` | the persona-space explorer: base cloud, shift arrows, any 3 principal components |
| `geometry.html` | the geometry lab: three interactive instruments, no static figures |

### The geometry lab

Three tools behind tabs. Everything is computed in the browser from exported structure, so you
drive it rather than read it.

**Vector field.** Fits `s(p) = (p − t) A` to the persona shifts in the base 3D PCA basis, then
flows particles along that field. Rotate and zoom. Toggle the cloud, the real shift arrows, the
fitted field on a grid, the streamlines, the attractor fixed point and the assistant axis. Grid
density, flow speed and arrow scale are sliders. The panel reports the three eigenvalues, how
many contract, and the fit residual, which tells you how much of the drift the linear field
actually explains.

**Persistent homology.** Drag ε and watch the Vietoris-Rips complex assemble. β₀ is exact,
because minimum spanning tree edge weights are precisely the H₀ death times. β₁ comes from
ripser pairs computed on the full cosine distance matrix. The barcodes and Betti curves update
live with a playhead, and the ε axis rescales per role to where the structure actually is. Press
play to animate the filtration. Switch between the base model and each fine-tune to see the
shape change.

**Shift modes.** The unit shift directions embedded in 2D, coloured by orientation mode,
along-axis projection, magnitude or coherence. Hover any point for the persona and its numbers.
A stacked magnitude histogram and a per-persona along-axis strip sit alongside.

## What you can do

- **Model family** — Qwen2.5-7B / 14B / 32B, Qwen3-32B, Llama-3.1-8B, Gemma-3-12B. Each has its
  own basis, taken from the PCA of that family's base cloud, so every fine-tune of a family is
  directly comparable.
- **Principal components** — pick which three of the top eight components form the X, Y and Z
  axes, either from the dropdowns or the preset buttons. PC1-3 is the default view. Later
  components hold real structure that the first three hide, and the panel shows how much
  variance the chosen triple covers.
- **Fine-tunes** — click chips to overlay one or several at once. Comparing bad-medical against
  the good-medical control in one view is the reason multi-select exists.
- **Colour arrows by**
  - `along assistant axis` — red moved away from assistant-like, blue moved toward
  - `shift magnitude` — how far the persona moved
  - `coherence` — how closely it followed the global drift
  - `per-persona rotation` — angle between its base and fine-tuned vector
  - `orientation cluster` — the k=2 split on shift direction
  - `persona domain` — finance / medical / sports / other, by keyword
  - `which fine-tune` — one colour per fine-tune, for overlays
- **Layers** — toggle the cloud, arrows, labels, axes, and the assistant/default anchors.
- **Find persona** — type a name to ring and label it.
- **Hover** — read that persona's features for the selected fine-tune.

The base cloud is coloured by PC1, which runs helpful to characterful.

## Sharing a view

State lives in the URL, so a view can be linked or scripted:

```
?fam=Qwen2.5-32B&orgs=bad-medical,GOOD-medical%20(control)&color=organism
?fam=Gemma-3-12B&pc=1,2,3        # every arrow parallel: a rigid translation, not a rotation
?fam=Qwen2.5-32B&pc=4,5,6        # structure that PC1-3 hides
```

## Files

| file | role |
|---|---|
| `build_data.py` | persona vectors at each family's ℓ*, top 8 principal components, per-persona features, scale diagnostics |
| `build_geom_data.py` | the lab's data: fitted field `A` and fixed point, MST + kNN edges, ripser H₁ pairs, orientation embedding |
| `index.html` | the explorer, canvas 3D, no external dependencies |
| `geometry.html` | the geometry lab, three interactive tools, no external dependencies |
| `serve.py` | static server with caching disabled so new data shows up |
| `data/` | one JSON per family, about 220 KB total |

Data comes from the vectors archived in `unrulyabstractions/bluedot-tais-project`.
