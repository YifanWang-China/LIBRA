"""Evaluation harness for Sequential AFA, Shared-Quota Cohort Triage, and Latency."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.metrics import auc as sk_auc
import torch

from libra.core import compute_group_avail, eval_metric, groups_to_feat_mask


def make_baseline_partial_context(
    m_data: torch.Tensor,
    groups: tuple[tuple[int, ...], ...],
    seed: int,
    max_init_groups: int = 3,
) -> torch.Tensor:
    """Create deterministic heterogeneous baseline context mg_base [N, G] with 1..max_init_groups observed."""
    gen = torch.Generator(device="cpu").manual_seed(seed + 54321)
    n_samples = len(m_data)
    n_groups = len(groups)
    mg_avail = compute_group_avail(m_data.cpu(), groups)
    cap = min(max_init_groups, max(1, n_groups // 3))
    ks = torch.randint(1, cap + 1, (n_samples, 1), generator=gen)
    noise = torch.rand((n_samples, n_groups), generator=gen) * mg_avail - 10.0 * (1.0 - mg_avail)
    ranks = noise.argsort(dim=1, descending=True).argsort(dim=1)
    return (ranks < ks).float() * mg_avail


@torch.no_grad()
def evaluate_sequential_and_quota(
    agent: Any,
    split,
    device: torch.device,
    split_seed: int | None = None,
    use_cdf: bool = True,
    quota_fractions: tuple[float, ...] = (0.25, 0.50, 0.75),
) -> dict[str, Any]:
    """Evaluate an agent on both Sequential AFA (k=0..B_max) and Shared-Quota Cohort Triage."""
    assert split.X_test_std is not None and split.y_test is not None and split.M_test is not None
    actual_split_seed = int(getattr(split, "split_seed", 5) if split_seed is None else split_seed)
    xs = split.X_test_std.to(device)
    xc = (split.X_test_cdf if use_cdf else split.X_test_std).to(device)
    md = split.M_test.to(device)
    yt = split.y_test

    n_te, n_feat = xs.shape
    n_groups = len(split.groups)
    mg_av = compute_group_avail(md, split.groups)
    mg_acq = torch.zeros((n_te, n_groups), device=device)
    mf_acq = torch.zeros_like(md)

    def _predict(mf: torch.Tensor) -> torch.Tensor:
        if hasattr(agent, "predict_proba"):
            try:
                return agent.predict_proba(xs, xc, mf)
            except TypeError:
                return agent.predict_proba(xs, mf)
        raise TypeError("Agent must implement predict_proba")

    t0 = time.perf_counter()
    p0 = _predict(mf_acq)
    seq_curve = [eval_metric(p0, yt, split.metric)]

    for step in range(split.max_budget):
        sc, _ = _call_score_groups(agent, xs, xc, mf_acq, mg_acq, mg_av, rem_steps=split.max_budget - step)
        elig = (1.0 - mg_acq) * mg_av
        has_e = elig.max(dim=1, keepdim=True).values > 0.5
        safe = torch.where(has_e, sc, (1.0 - mg_acq) * 1e-3 - mg_acq * 1e9)
        mg_acq.scatter_(1, safe.argmax(dim=1, keepdim=True), 1.0)
        mf_acq = groups_to_feat_mask(mg_acq, split.groups, n_feat) * md
        seq_curve.append(eval_metric(_predict(mf_acq), yt, split.metric))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    seq_auc = float(sk_auc(np.arange(split.max_budget + 1), np.asarray(seq_curve)) / max(1, split.max_budget))

    # Shared-quota cohort triage from heterogeneous partial baseline context, ranked by `priority`
    mg_base = make_baseline_partial_context(split.M_test, split.groups, seed=7000 + actual_split_seed, max_init_groups=3).to(device)
    mf_base = groups_to_feat_mask(mg_base, split.groups, n_feat) * md
    b0_metric = eval_metric(_predict(mf_base), yt, split.metric)

    g_scores, priority = _call_score_groups(agent, xs, xc, mf_base, mg_base, mg_av, rem_steps=1)
    elig_q = (1.0 - mg_base) * mg_av
    has_elig = elig_q.max(dim=1).values > 0.5
    valid_prio = torch.where(has_elig, priority, torch.full_like(priority, -1e12))
    order = valid_prio.argsort(descending=True)
    max_elig_patients = int(has_elig.sum().item())
    chosen_g = g_scores.argmax(dim=1)

    quotas: dict[str, dict[str, float]] = {}
    for qf in quota_fractions:
        q_int = min(int(round(qf * n_te)), max_elig_patients)
        mg_q = mg_base.clone()
        if q_int > 0:
            sel = order[:q_int]
            mg_q[sel, chosen_g[sel]] = 1.0
        mf_q = groups_to_feat_mask(mg_q, split.groups, n_feat) * md
        q_metric = eval_metric(_predict(mf_q), yt, split.metric)
        quotas[f"q{int(round(qf * 100))}"] = {"metric": float(q_metric)}

    return {
        "seq_curve": [float(v) for v in seq_curve],
        "seq_auc": float(seq_auc),
        "final": float(seq_curve[-1]),
        "ms_per_sample": float(elapsed_ms / max(1, n_te)),
        "shared_quota": {
            "base": float(b0_metric),
            "quotas": quotas,
        },
    }


def _call_score_groups(
    agent: Any,
    xs: torch.Tensor,
    xc: torch.Tensor,
    mf: torch.Tensor,
    mg_acq: torch.Tensor,
    mg_av: torch.Tensor,
    rem_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    try:
        return agent.score_groups(xs, xc, mf, mg_acq, mg_av, rem_steps=rem_steps)
    except TypeError:
        return agent.score_groups(xs, mf, mg_acq, mg_av, rem_steps=rem_steps)
