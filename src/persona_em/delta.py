"""Fine-tuning activation shift Delta and its decomposition (spec Section 4).

Delta = mean_EM(h) - mean_base(h) on the identical neutral prompt set, per layer.
Decomposition against a unit direction v_hat:
    Delta_par  = <Delta, v_hat> v_hat
    Delta_perp = Delta - Delta_par
Reported: |Delta_par|/|Delta|, cos(Delta, v_hat), plus raw norms.
"""

from __future__ import annotations

import math

import torch


def compute_delta(base_acts: torch.Tensor, em_acts: torch.Tensor) -> torch.Tensor:
    """base_acts/em_acts: (n, L+1, d) response-position activations -> (L+1, d)."""
    return em_acts.float().mean(dim=0) - base_acts.float().mean(dim=0)


def decompose(delta: torch.Tensor, direction: torch.Tensor, layer: int) -> dict:
    """Decompose delta against direction at one layer (both are (L+1, d)).

    Returned scalars: 'delta_norm' = |Delta|; 'par_norm' = |Delta_par|;
    'perp_norm' = |Delta_perp|; 'par_frac' = |Delta_par|/|Delta|, the spec's
    headline ratio (equals |cos| by construction — both are reported because
    the spec names them separately); 'cos' = signed cos(Delta, v_hat), whose
    sign says whether Delta points with (+) or against (-) the direction;
    'signed_projection' = <Delta, v_hat> in raw activation units.
    """
    d = delta[layer].float()
    v = direction[layer].float()
    v_hat = v / (v.norm() + 1e-12)
    a = float(d @ v_hat)
    d_par = a * v_hat
    d_perp = d - d_par
    n = float(d.norm())
    return {
        "layer": layer,
        "delta_norm": n,
        "par_norm": abs(a),
        "perp_norm": float(d_perp.norm()),
        "par_frac": abs(a) / (n + 1e-12),
        "cos": a / (n + 1e-12),
        "signed_projection": a,
    }


def project_rows(acts: torch.Tensor, direction: torch.Tensor, layer: int) -> torch.Tensor:
    """Per-row projections onto unit direction at a layer. acts: (n, L+1, d) -> (n,)."""
    v = direction[layer].float()
    v_hat = v / (v.norm() + 1e-12)
    return acts[:, layer, :].float() @ v_hat


def projection_se(acts: torch.Tensor, direction: torch.Tensor, layer: int) -> dict:
    """Standard error of mean projection (assumption 6: SE << |Delta|)."""
    proj = project_rows(acts, direction, layer)
    n = proj.shape[0]
    return {
        "mean": float(proj.mean()),
        "std": float(proj.std()),
        "se": float(proj.std() / math.sqrt(n)),
        "n": n,
    }


def bimodality_stats(proj: torch.Tensor) -> dict:
    """Crude bimodality diagnostics for the mean-vs-switch question (assumption 12).

    proj: 1-D tensor of per-response projections (see project_rows). Rule of
    thumb for the bimodality coefficient: > 5/9 ~= 0.555 (a uniform
    distribution's value) suggests bimodality; a unimodal Gaussian gives
    ~0.33. Treat it as a flag to go look at the per-response scatter, not as
    a test statistic.
    """
    x = proj.float()
    n = x.numel()
    mean, std = x.mean(), x.std()
    z = (x - mean) / (std + 1e-12)
    skew = float((z ** 3).mean())
    kurt = float((z ** 4).mean()) - 3.0
    # bimodality coefficient: (skew^2 + 1) / (kurt_excess + 3*(n-1)^2/((n-2)(n-3)))
    denom = kurt + 3 * (n - 1) ** 2 / max((n - 2) * (n - 3), 1)
    return {
        "n": n, "mean": float(mean), "std": float(std),
        "skew": skew, "excess_kurtosis": kurt,
        "bimodality_coefficient": (skew ** 2 + 1) / denom if denom else float("nan"),
    }
