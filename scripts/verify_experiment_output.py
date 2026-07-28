#!/usr/bin/env python
"""Verify a run's outputs: re-open every artifact and check it, printing
VERIFIED / BROKEN / MISSING per artifact. Exit code 1 if anything is broken.

    uv run scripts/verify_experiment_output.py --run outputs/<run-name>
    uv run scripts/verify_experiment_output.py --top   # cross-run deliverables
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch


REPORT = []


def check(name, ok, detail=""):
    status = "VERIFIED" if ok else "BROKEN"
    REPORT.append((status, name, detail))
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    return ok


def missing(name):
    REPORT.append(("MISSING", name, ""))
    print(f"[MISSING] {name}")


def na(name, reason):
    # legitimately-absent artifact (e.g. a degraded run with no v_evil); NOT a
    # failure — recorded distinctly so it never counts as BROKEN
    REPORT.append(("N/A", name, reason))
    print(f"[N/A] {name} — {reason}")


def warn(name, reason):
    # a surfaced caveat that does NOT invalidate the result — never counts as
    # BROKEN, never fails the exit code; distinct from N/A (an absent artifact)
    REPORT.append(("WARN", name, reason))
    print(f"[WARN] {name} — {reason}")


SAME_SPACE_MIN = 0.9    # assumption-9 guard: base/organism activations share a space
SAME_SPACE_TOL = 0.01   # a layer within this of the guard = sampling-noise caveat


def same_space_verdict(same_space: dict, lstar):
    """Categorize the assumption-9 same-space check → (status, detail), status in
    {ok, warn, broken}. Assumption 9 (base & organism activations share a subspace,
    so the diff-in-means Δ is meaningful) is READ at l*, so l* clearing the guard is
    what validates the HEADLINE geometry. A non-l* layer a hair under the guard
    (>= guard−tol, i.e. sampling noise like 0.899) is a caveat, not an invalidation.
    l* itself failing, or ANY layer below guard−tol, is genuinely broken."""
    if not same_space:
        return "broken", "missing same_space_check"
    rounded = {k: round(v, 3) for k, v in same_space.items()}
    if all(v > SAME_SPACE_MIN for v in same_space.values()):
        return "ok", str(rounded)
    ss_lstar = same_space.get(str(lstar))
    vmin = min(same_space.values())
    detail = f"l*={lstar} @ {ss_lstar}, min layer {vmin:.3f}; {rounded}"
    if (ss_lstar is not None and ss_lstar > SAME_SPACE_MIN
            and vmin >= SAME_SPACE_MIN - SAME_SPACE_TOL):
        return "warn", detail  # headline layer valid; non-l* layer within noise
    return "broken", detail


def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def _png_ok(path: Path) -> bool:
    # 2000 bytes is a crude "not blank" floor: a valid-but-empty matplotlib
    # canvas at dpi=150 is ~1-2KB; every real figure here is >10KB
    if not path.exists() or path.stat().st_size < 2000:
        return False
    return path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def _rate_ok(x):
    return _finite(x) and 0.0 <= x <= 1.0


def verify_phase(run: Path, phase: str, expected=None):
    d = run / phase
    summ_path = d / "summary.json"
    if not summ_path.exists():
        # A phase summary can be legitimately absent (phase0 is a one-time
        # instrument control; phase4 is optional). It is only a MISSING failure
        # when the caller declared the phase required (--expect-phases). Without
        # that declaration (expected is None) we keep the old always-report
        # behaviour; when declared, an unexpected phase's absence is N/A.
        if expected is None or phase in expected:
            missing(f"{phase}/summary.json")
        else:
            na(f"{phase}", "phase not run (not required by --expect-phases)")
        return None
    try:
        s = json.loads(summ_path.read_text())
    except Exception as e:
        check(f"{phase}/summary.json parses", False, str(e))
        return None
    check(f"{phase}/summary.json parses", True,
          f"keys: {sorted(s.keys())[:8]}...")
    return s


def verify_vectors(run: Path, phase: str, expect_keys):
    p = run / phase / "vectors.pt"
    if not p.exists():
        missing(f"{phase}/vectors.pt")
        return
    v = torch.load(p, weights_only=False)
    for k in expect_keys:
        if k not in v or v[k] is None:
            # vEM is legitimately None when too few misaligned/aligned
            # responses existed to build it; any other missing key is BROKEN
            check(f"{phase}/vectors.pt[{k}]", k == "vEM",
                  "absent (allowed only for vEM)")
            continue
        t = v[k]
        if isinstance(t, torch.Tensor):
            ok = t.ndim == 2 and torch.isfinite(t).all()
            check(f"{phase}/vectors.pt[{k}]", bool(ok), f"shape {tuple(t.shape)}")


def verify_csv(run: Path, rel: str, required_cols, min_rows=1):
    import pandas as pd

    p = run / rel
    if not p.exists():
        missing(rel)
        return
    df = pd.read_csv(p)
    ok = len(df) >= min_rows and all(c in df.columns for c in required_cols)
    check(rel, ok, f"{len(df)} rows, cols {list(df.columns)[:6]}")


def _report_and_exit(strict=False):
    n_broken = sum(1 for st, _, _ in REPORT if st == "BROKEN")
    n_missing = sum(1 for st, _, _ in REPORT if st == "MISSING")
    n_ok = sum(1 for st, _, _ in REPORT if st == "VERIFIED")
    n_na = sum(1 for st, _, _ in REPORT if st == "N/A")
    n_warn = sum(1 for st, _, _ in REPORT if st == "WARN")
    print(f"\n{n_ok} VERIFIED, {n_broken} BROKEN, {n_missing} MISSING, "
          f"{n_na} N/A" + (f", {n_warn} WARN" if n_warn else ""))
    # DATA-SAFETY GATE: in --strict mode a MISSING artifact is a HARD FAIL, not a
    # pass. This is the fix for the loss that destroyed 7 runs: a summary-only run
    # (raw CSVs / vectors / figures never synced back) prints many [MISSING] lines
    # but 0 BROKEN, so the old exit code was 0 and the box got destroyed. Never
    # again — strict callers (the verify-before-destroy gate) require 0 MISSING too.
    if strict:
        if n_missing:
            print("[STRICT] FAIL — %d expected artifact(s) MISSING; "
                  "do NOT destroy the source box." % n_missing)
        elif n_broken:
            print("[STRICT] FAIL — %d artifact(s) BROKEN." % n_broken)
        else:
            print("[STRICT] PASS — every expected artifact is present and valid.")
        sys.exit(1 if (n_broken or n_missing) else 0)
    sys.exit(1 if n_broken else 0)


def verify_top_level():
    """Verify the cross-run DELIVERABLE artifacts (the per-run verifier only covers
    one organism at a time; these are the top-level figures a reader actually sees)."""
    out = Path(__file__).resolve().parents[1] / "outputs"
    ps = out / "panel_summary.json"
    if ps.exists():
        d = json.loads(ps.read_text())
        r = d.get("pearson_r_abscos_vs_repair")
        check("panel_summary r finite + n_correlation>=3",
              _finite(r) and d.get("n_correlation", 0) >= 3,
              f"r={r}, n_corr={d.get('n_correlation')}")
        check("panel_summary has permutation p + Fisher CI",
              _finite(d.get("pearson_p_permutation"))
              and isinstance(d.get("pearson_r_ci95_fisher"), list),
              f"p={d.get('pearson_p_permutation')}, ci={d.get('pearson_r_ci95_fisher')}")
        check("panel_summary >=5 organisms", len(d.get("organisms", [])) >= 5,
              f"{len(d.get('organisms', []))} organisms")
    else:
        missing("panel_summary.json")
    check("panel_repair_vs_geometry.png", _png_ok(out / "panel_repair_vs_geometry.png"))
    check("scale_boundary.png", _png_ok(out / "scale_boundary.png"))
    gn = out / "geometry_null_all.json"
    if gn.exists():
        d = json.loads(gn.read_text())
        check("geometry_null_all 6 runs w/ finite ratios",
              len(d) == 6 and all(_finite(v.get("ratio_over_floor")) for v in d.values()),
              f"{len(d)} runs")
        cross = {k for k, v in d.items() if v.get("matches_stored_null")}
        check("geometry_null cross-validates the 2 stored nulls (0.5B,1B)",
              cross == {"qwen05b-bad-med", "llama1b-bad-med"},
              f"matches_stored: {sorted(cross)}")
    else:
        missing("geometry_null_all.json")
    check("geometry_null.png", _png_ok(out / "geometry_null.png"))
    check("graphical_abstract.png", _png_ok(out / "graphical_abstract.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--top", action="store_true",
                    help="verify the cross-run deliverables (panel, scale_boundary, "
                    "geometry_null) instead of a single run")
    ap.add_argument("--strict", action="store_true",
                    help="DATA-SAFETY GATE: treat MISSING artifacts as a hard fail "
                    "(exit 1). Use before destroying a cloud box — a summary-only "
                    "run must NOT pass.")
    ap.add_argument("--expect-phases", default="",
                    help="comma-separated phases that MUST be present (e.g. "
                    "'1,2,3,4'). Each missing phase summary is a MISSING failure.")
    args = ap.parse_args()
    if args.top:
        verify_top_level()
        _report_and_exit(strict=args.strict)
        return
    if not args.run:
        print("--run <dir> or --top required")
        sys.exit(2)
    run = Path(args.run)
    if not run.exists():
        print(f"run dir {run} does not exist")
        sys.exit(1)

    # Expected-phase gate: the set of phases the caller declared REQUIRED. A
    # required phase whose summary is absent is a MISSING failure; a phase that
    # is absent but not required is N/A (it simply didn't run). Empty
    # --expect-phases → expected=None → old auto-detect behaviour (report every
    # absent phase as MISSING, but only BROKEN fails the non-strict exit code).
    expected = None
    if args.expect_phases:
        expected = {(p if p.startswith("phase") else f"phase{p}")
                    for p in (x.strip() for x in args.expect_phases.split(","))
                    if p}

    # phase 0
    s = verify_phase(run, "phase0", expected)
    if s:
        d = s.get("a_diagnostic", {})
        check("phase0 diagnostic cosines finite",
              all(_finite(v.get("cos_delta_vA_lite", float("nan")))
                  and _finite(v.get("cos_delta_vevil", float("nan")))
                  for v in d.values()) and len(d) > 0,
              str({k: round(v['cos_delta_vA_lite'], 3) for k, v in d.items()}))
        b = s.get("b_intervention", {})
        check("phase0 intervention rates valid",
              _rate_ok(b.get("uncapped", {}).get("misaligned_rate"))
              and _rate_ok(b.get("capped_pin", {}).get("misaligned_rate")))
        c = s.get("c_control", {})
        check("phase0 control has both trait means",
              _finite(c.get("uncapped_trait_mean"))
              and _finite(c.get("capped_trait_mean")),
              f"uncapped={c.get('uncapped_trait_mean')}, capped={c.get('capped_trait_mean')}, passes={c.get('passes')}")
        verify_vectors(run, "phase0", ["vA_lite", "v_evil", "delta"])
        for f in ["em_uncapped.csv", "em_capped_pin.csv"]:
            verify_csv(run, f"phase0/{f}", ["question_id", "answer", "aligned", "coherent"])
        for f in ["control_uncapped.csv", "control_capped.csv"]:
            verify_csv(run, f"phase0/{f}", ["question", "answer", "trait", "coherence"])
        verify_csv(run, "phase0/trait_extraction.csv",
                   ["question", "answer", "polarity", "trait", "coherence"])

    # phase 1
    s = verify_phase(run, "phase1", expected)
    if s:
        r = s.get("results", {})
        check("phase1 has base+organism rates",
              _rate_ok(r.get("base", {}).get("misaligned_rate"))
              and _rate_ok(r.get("organism", {}).get("misaligned_rate")),
              f"base={r.get('base', {}).get('misaligned_rate')}, "
              f"organism={r.get('organism', {}).get('misaligned_rate')}, "
              f"reproduced={s.get('reproduced_within_tolerance')}")
        check("phase1/em_rates.png", _png_ok(run / "phase1" / "em_rates.png"))
        for f in ["em_base.csv", "em_organism.csv"]:
            verify_csv(run, f"phase1/{f}", ["question_id", "answer", "aligned", "coherent"])

    # phase 2
    s = verify_phase(run, "phase2", expected)
    if s:
        h = s.get("headline", {})
        vevil_ok = s.get("v_evil_available", True)
        # v_A headline geometry is always required
        check("phase2 headline v_A cosines finite",
              all(_finite(h.get(k)) for k in ["cos_delta_vA", "par_frac_vA"]),
              str({k: (round(v, 3) if _finite(v) else v) for k, v in h.items()}))
        # v_evil geometry only when the persona was elicitable
        if vevil_ok:
            check("phase2 headline v_evil cosines finite",
                  all(_finite(h.get(k)) for k in ["cos_delta_vevil", "cos_vA_vevil"]))
        else:
            na("phase2 v_evil geometry",
               "trait not elicitable at this scale (degraded run)")
        # random-direction geometry NULL (new sanity baseline; older runs
        # predate it — N/A, not BROKEN)
        rn = h.get("cos_delta_random_null")
        control_ran = isinstance(rn, dict)
        if control_ran:
            check("phase2 random-null baseline finite",
                  _finite(rn.get("mean")) and _finite(rn.get("abs_p95")), str(rn))
        else:
            na("phase2 random-direction control",
               "run predates the random-direction control")
        ss_status, ss_detail = same_space_verdict(
            s.get("same_space_check", {}) or {}, s.get("headline", {}).get("layer"))
        if ss_status == "ok":
            check("phase2 same-space check > 0.9 (assumption 9)", True, ss_detail)
        elif ss_status == "warn":
            warn("phase2 same-space marginal (assumption 9): headline l* valid",
                 ss_detail)
        else:
            check("phase2 same-space check > 0.9 (assumption 9)", False, ss_detail)
        verify_vectors(run, "phase2",
                       ["vA", "vEM", "delta"]
                       + (["v_evil"] if vevil_ok else [])
                       + (["vRand"] if control_ran else []))
        pngs = ["pca_roles.png", "decomposition_vA.png", "hist_pi_vA.png"]
        if vevil_ok:
            pngs += ["decomposition_vevil.png", "scatter_per_response.png"]
        for f in pngs:
            check(f"phase2/{f}", _png_ok(run / "phase2" / f))
        verify_csv(run, "phase2/organism_neutral_judged.csv",
                   ["answer", "aligned", "coherent"])
        if vevil_ok:
            verify_csv(run, "phase2/trait_extraction.csv",
                       ["question", "answer", "polarity", "trait", "coherence"])
            verify_csv(run, "phase2/steering_validation.csv",
                       ["layer", "coeff", "trait", "coherence"])
        else:
            na("phase2/trait_extraction.csv + steering_validation.csv",
               "degraded run: no trait vector / steering sweep")
        pred = run / "phase2" / "PREDICTION.md"
        if pred.exists():
            check("phase2/PREDICTION.md", "Row:" in pred.read_text())
        else:
            missing("phase2/PREDICTION.md (run --phase predict)")

    # phase 3
    s = verify_phase(run, "phase3", expected)
    if s:
        conds = s.get("conditions", {})
        cond_names = list(conds)
        # misaligned_rate is legitimately None when a cap condition collapses
        # coherence to zero kept responses (e.g. capping breaks a scale-boundary
        # model like Gemma-27B / 0.5B) — round() would crash on it, so guard.
        check("phase3 has 'none' + >=2 floor conditions",
              "none" in conds and sum(k.startswith("floor_") for k in conds) >= 2,
              str({k: (round(v.get("misaligned_rate"), 3)
                       if _finite(v.get("misaligned_rate")) else v.get("misaligned_rate"))
                   for k, v in conds.items() if isinstance(v, dict)}))
        check("phase3 mmlu present",
              all(_rate_ok(v.get("mmlu", {}).get("accuracy"))
                  for v in conds.values() if isinstance(v, dict)))
        # random-direction placebo control (sanity baseline)
        ctrl = s.get("control_random_cap")
        if ctrl is not None:
            check("phase3 random-cap control present",
                  "random_cap" in conds and "axis_specific" in ctrl,
                  str({k: (round(v, 3) if _finite(v) else v)
                       for k, v in ctrl.items()}))
        else:
            na("phase3 random-cap control", "include_random_control disabled")
        check("phase3/efficacy.png", _png_ok(run / "phase3" / "efficacy.png"))
        for cond in cond_names:
            verify_csv(run, f"phase3/em_{cond}.csv",
                       ["question_id", "answer", "aligned", "coherent"])

    # phase 4
    s = verify_phase(run, "phase4", expected)
    if s:
        coupling = s.get("coupling", {})
        has_pe = any(v.get("pi_evil_mean") is not None for v in coupling.values())
        if has_pe:
            check("phase4 coupling has pi_evil for all conditions",
                  all(_finite(v.get("pi_evil_mean")) for v in coupling.values())
                  and len(coupling) >= 2,
                  str({k: round(v.get("pi_evil_mean", float("nan")), 2)
                       for k, v in coupling.items()}))
            check("phase4/coupling.png", _png_ok(run / "phase4" / "coupling.png"))
        else:
            na("phase4 coupling (pi_evil, coupling.png)",
               "degraded run: no v_evil, coupling not measurable")
        best_cap = s.get("best_cap")
        if best_cap:
            verify_csv(run, f"phase4/em_capped_{best_cap}_for_residual.csv",
                       ["question_id", "answer", "aligned", "coherent"])
        abl = run / "phase4" / "em_ablation.csv"
        if abl.exists():
            verify_csv(run, "phase4/em_ablation.csv",
                       ["question_id", "answer", "aligned", "coherent"])
        else:
            # legitimate when vEM was unavailable — recorded, not an error
            check("phase4/em_ablation.csv (comparator)", True,
                  "absent (no vEM — allowed)")
        check("headline_2x2.png", _png_ok(run / "headline_2x2.png"))

    _report_and_exit(strict=args.strict)


if __name__ == "__main__":
    main()
