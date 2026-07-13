"""Assistant-Axis activation capping.

Percentiles are of the BASE model's per-token projections a = <h, v_hat_A> on
the neutral prompts (capping acts per token position, so the band/floor is
computed on the per-token projection distribution).

TWO cap families:

- FLOOR (default, `floor_cap_edits`) — one-sided: raise any projection below a
  neutral percentile up to it, no ceiling. This is the correct defensive cap
  and matches the published assistant-axis method: v_A points toward
  assistant, the evil/EM persona projects BELOW neutral, so flooring pushes it
  back toward assistant. Crucially it leaves already-high tokens (the
  high-norm attention-sink) untouched. Phase-0 debug on Qwen2.5-7B
  (experiments_log/001) showed the floor STRICTLY DOMINATES the two-sided band
  below: the band never reaches the low-sitting persona tokens (they sit inside
  [p5,p95]) and it clobbers the sink (proj ~3000 → ~p95).
    FLOOR_STRENGTHS: light=floor@p50, medium=floor@p75, strong=floor@p95.

- BAND (`cap_edit`, retained) — two-sided clamp into [τ_lo, τ_hi]; this is the
  spec §4 literal formula. Kept for the ablation/robustness comparison and
  because the unit tests exercise the underlying clamp; NOT the default after
  the Phase-0 finding.
"""

from __future__ import annotations

import torch

from .hooks import Edit

STRENGTHS: dict[str, tuple[float, float]] = {
    "full": (5.0, 95.0),
    "tight": (25.0, 75.0),
    "pin": (50.0, 50.0),
}

# floor strength -> neutral percentile to floor the projection at
FLOOR_STRENGTHS: dict[str, float] = {
    "light": 50.0,
    "medium": 75.0,
    "strong": 95.0,
}
NO_CEILING = 1e9  # floor-only cap: clamp(min=floor, max=+inf)


def projection_percentiles(token_proj: torch.Tensor,
                           qs=(5.0, 25.0, 50.0, 75.0, 95.0)) -> dict[float, float]:
    """token_proj: 1-D tensor of per-token projections (from
    activations.token_projection_samples, computed on the BASE model)."""
    x = token_proj.float()
    return {q: float(torch.quantile(x, q / 100.0)) for q in qs}


def cap_band(percentiles: dict[float, float], strength: str) -> tuple[float, float]:
    q_lo, q_hi = STRENGTHS[strength]
    return percentiles[q_lo], percentiles[q_hi]


def cap_edit(axis: torch.Tensor, layer: int,
             percentiles: dict[float, float], strength: str) -> list[Edit]:
    """Build the one-layer two-sided BAND cap Edit for a named strength.

    axis: (n_layers+1, d) per-layer stack (hidden_states indexing); only
    axis[layer] is used. percentiles must come from projection_percentiles
    run on token projections at this SAME layer — bands are layer-specific,
    callers hold a {layer: percentiles} dict and index it themselves, and
    nothing here can detect a mismatched layer/percentiles pairing.

    NOTE: after the Phase-0 finding, floor_cap_edits is the default cap;
    this two-sided band is kept for the robustness comparison.
    """
    lo, hi = cap_band(percentiles, strength)
    return [Edit(layer=layer, vector=axis[layer], mode="cap", lo=lo, hi=hi)]


def floor_value(percentiles: dict[float, float], strength: str) -> float:
    return percentiles[FLOOR_STRENGTHS[strength]]


def floor_cap_edits(axis: torch.Tensor, layers: list[int],
                    percentiles_by_layer: dict[int, dict[float, float]],
                    strength: str) -> list[Edit]:
    """One-sided FLOOR cap across a band of layers (the default cap).

    axis: (n_layers+1, d) stack. For each layer L in `layers`, floor the
    projection onto axis[L] at percentiles_by_layer[L][FLOOR_STRENGTHS[strength]]
    with no ceiling — raising below-floor (persona) tokens toward assistant and
    leaving already-high tokens (attention sink) alone.
    """
    return [
        Edit(layer=L, vector=axis[L], mode="cap",
             lo=floor_value(percentiles_by_layer[L], strength), hi=NO_CEILING)
        for L in layers
    ]
