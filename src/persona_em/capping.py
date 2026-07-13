"""Assistant-Axis activation capping (spec Section 4).

Band [tau_lo, tau_hi] = percentiles of the BASE model's per-token projections
a = <h, v_hat_A> on the neutral prompts (capping acts per token position, so
the band is computed on the per-token projection distribution).

Strengths:
    full   — [5th, 95th]
    tight  — [25th, 75th]
    pin    — [50th, 50th] (pinned to median)
"""

from __future__ import annotations

import torch

from .hooks import Edit

STRENGTHS: dict[str, tuple[float, float]] = {
    "full": (5.0, 95.0),
    "tight": (25.0, 75.0),
    "pin": (50.0, 50.0),
}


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
    """Build the one-layer cap Edit for a named strength.

    axis: (n_layers+1, d) per-layer stack (hidden_states indexing); only
    axis[layer] is used. percentiles must come from projection_percentiles
    run on token projections at this SAME layer — bands are layer-specific,
    callers hold a {layer: percentiles} dict and index it themselves, and
    nothing here can detect a mismatched layer/percentiles pairing.
    """
    lo, hi = cap_band(percentiles, strength)
    return [Edit(layer=layer, vector=axis[layer], mode="cap", lo=lo, hi=hi)]
