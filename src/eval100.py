"""Unified evaluation harness for Experiment 100 (Sequential AFA + Shared-Quota Cohort Triage)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from typing import Any

import numpy as np
from sklearn.metrics import auc as sk_auc
import torch
import torch.nn.functional as F

from baselines100 import compute_group_avail, groups_to_feat_mask
from libra105 import eval_metric
SCOPEPlanner = object


@torch.no_grad()
def evaluate_sequential_afa(
    policy: Any,
    predictor_fn,
    X_std: torch.Tensor,
    X_cdf: torch.Tensor,
    y: torch.Tensor,
    M_data: torch.Tensor,
    groups: tuple[tuple[int, ...], ...],
    max_budget: int,
    metric: str,
    device: torch.device,
) -> dict[str, Any]:
    """Run zero-start sequential active feature acquisition from step 0 to max_budget."""
    xs = X_std.to(device)
    xc = X_cdf.to(device)
    md = M_data.to(device)
    n_samples, n_feat = xs.shape
    n_groups = len(groups)

    mg_avail = compute_group_avail(md, groups)
    mg_acq = torch.zeros((n_samples, n_groups), device=device)
    mf_acq = torch.zeros_like(md)

    probs0 = predictor_fn(xs, xc, mf_acq)
    curve = [eval_metric(probs0, y, metric)]
    picks_per_step: list[np.ndarray] = []

    for step in range(max_budget):
        rem = max_budget - step
        g_scores, _ = policy.score_groups(xs, xc, mf_acq, mg_acq, mg_avail, rem_steps=rem)
        elig = (1.0 - mg_acq) * mg_avail
        has_elig = elig.max(dim=1).values > 0.5
        # Fallback if a patient has already exhausted all available features in M_data
        safe_scores = torch.where(has_elig.unsqueeze(1), g_scores, (1.0 - mg_acq) * 1e-3 - mg_acq * 1e9)
        chosen = safe_scores.argmax(dim=1)
        picks_per_step.append(chosen.detach().cpu().numpy())

        mg_acq.scatter_(1, chosen.unsqueeze(1), 1.0)
        mf_acq = groups_to_feat_mask(mg_acq, groups, n_feat) * md
        probs_t = predictor_fn(xs, xc, mf_acq)
        curve.append(eval_metric(probs_t, y, metric))

    curve_arr = np.asarray(curve, dtype=np.float64)
    norm_auc = float(sk_auc(np.arange(max_budget + 1), curve_arr) / max_budget)
    b_early = min(3, max_budget)
    return {
        "auc": norm_auc,
        "curve": [float(v) for v in curve_arr],
        "step0": float(curve_arr[0]),
        "step_early": float(curve_arr[b_early]),
        "step_final": float(curve_arr[-1]),
        "picks": np.stack(picks_per_step, axis=1),  # [N, max_budget]
    }


def make_baseline_partial_context(
    M_data: torch.Tensor,
    groups: tuple[tuple[int, ...], ...],
    seed: int,
    max_init_groups: int = 3,
) -> torch.Tensor:
    """Create a deterministic heterogeneous baseline context mask mg_base [N, G] where each
    patient already has 1..max_init_groups observed baseline groups before shared-quota triage.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed + 54321)
    n_samples = len(M_data)
    n_groups = len(groups)
    mg_avail = compute_group_avail(M_data.cpu(), groups)
    cap = min(max_init_groups, max(1, n_groups // 3))
    ks = torch.randint(1, cap + 1, (n_samples, 1), generator=gen)
    noise = torch.rand((n_samples, n_groups), generator=gen) * mg_avail - 10.0 * (1.0 - mg_avail)
    ranks = noise.argsort(dim=1, descending=True).argsort(dim=1)
    mg_base = ((ranks < ks).float() * mg_avail)
    return mg_base


@torch.no_grad()
def evaluate_shared_quota(
    policy: Any,
    predictor_fn,
    X_std: torch.Tensor,
    X_cdf: torch.Tensor,
    y: torch.Tensor,
    M_data: torch.Tensor,
    mg_base_cpu: torch.Tensor,
    groups: tuple[tuple[int, ...], ...],
    metric: str,
    device: torch.device,
    quotas: tuple[float, ...] = (0.25, 0.50, 0.75),
    static_order_scores: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Evaluate cohort-level shared-quota triage + personalized item selection across quotas."""
    xs = X_std.to(device)
    xc = X_cdf.to(device)
    md = M_data.to(device)
    n_samples, n_feat = xs.shape
    mg_avail = compute_group_avail(md, groups)
    mg_base = mg_base_cpu.to(device)
    mf_base = groups_to_feat_mask(mg_base, groups, n_feat) * md

    probs_base = predictor_fn(xs, xc, mf_base)
    base_metric = eval_metric(probs_base, y, metric)

    # One single cohort scoring pass handles ALL quota levels q in {0.25, 0.50, 0.75}!
    g_scores, priority = policy.score_groups(xs, xc, mf_base, mg_base, mg_avail, rem_steps=1)
    elig = (1.0 - mg_base) * mg_avail
    has_elig = elig.max(dim=1).values > 0.5
    valid_prio = torch.where(has_elig, priority, torch.full_like(priority, -1e12))
    order = valid_prio.argsort(descending=True)
    max_elig_patients = int(has_elig.sum().item())
    chosen_g = g_scores.argmax(dim=1)  # [N]

    res: dict[str, Any] = {"base": float(base_metric), "quotas": {}}
    for q in quotas:
        q_int = min(int(round(q * n_samples)), max_elig_patients)
        sel_patients = order[:q_int]
        mg_new = mg_base.clone()
        mg_new[sel_patients, chosen_g[sel_patients]] = 1.0
        mf_new = groups_to_feat_mask(mg_new, groups, n_feat) * md
        probs_new = predictor_fn(xs, xc, mf_new)
        m_val = eval_metric(probs_new, y, metric)

        q_key = f"q{int(round(q * 100))}"
        entry: dict[str, Any] = {
            "metric": float(m_val),
            "gain_over_base": float(m_val - base_metric),
            "allocated_count": int(q_int),
            "distinct_actions_used": int(len(torch.unique(chosen_g[sel_patients])) if q_int > 0 else 0),
        }

        # Optional attribution decomposition when static_order_scores is supplied
        if static_order_scores is not None and q_int > 0:
            s_ord = static_order_scores.to(device).unsqueeze(0).expand(n_samples, -1)
            s_elig = torch.where(elig > 0.5, s_ord, torch.full_like(s_ord, -1e9))
            default_g = s_elig.argmax(dim=1)
            mg_triage_static = mg_base.clone()
            mg_triage_static[sel_patients, default_g[sel_patients]] = 1.0
            mf_ts = groups_to_feat_mask(mg_triage_static, groups, n_feat) * md
            m_triage_static = eval_metric(predictor_fn(xs, xc, mf_ts), y, metric)
            entry["triage_plus_static_default"] = float(m_triage_static)
            entry["personalized_switching_gain"] = float(m_val - m_triage_static)

        res["quotas"][q_key] = entry
    return res
