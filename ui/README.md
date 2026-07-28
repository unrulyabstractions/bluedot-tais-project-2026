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

## What you can do

- **Model family** — Qwen2.5-7B / 14B / 32B, Llama-3.1-8B. Each has its own 3D basis, taken
  from the PCA of that family's base cloud, so every fine-tune of a family is directly comparable.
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
```

## Files

| file | role |
|---|---|
| `build_data.py` | reads persona vectors at each family's ℓ*, computes the 3D basis and per-persona features, writes `data/*.json` |
| `index.html` | the explorer, canvas 3D, no external dependencies |
| `serve.py` | static server with caching disabled so new data shows up |
| `data/` | one JSON per family, about 220 KB total |

Data comes from the vectors archived in `unrulyabstractions/bluedot-tais-project`.
