"""LIBRA v1.1: Scale-Aligned Trapezoidal Bellman & Zero-Parameter Double-Q (Experiment 109).

Fixes the `k_rem == 2` bootstrap unit mismatch in `libra105.py` / `baselines105.py`:
  1. In both `_populate_exact_q0_table` and the Stage-2 Bellman backup, `k_rem == 2` transitions
     to `k_next == 1`, where `policy_net.qk` is directly supervised on `0.5 * r_traj` in exact
     trajectory units (`r_traj`). We therefore always bootstrap directly from `qk` (`qk_tn`)
     rather than `0.5 * u1_tn` (which mixed `one_step` Hájek units with `trajectory` KL units).
  2. Adds an optional parameter-free Double-Q Bellman operator (`double_q: bool`): selects
     `g* = argmax_{g' in elig_next} policy_net.qk(s', k_next)` and evaluates `target_net.qk`
     at `g*` to reduce maximization overestimation variance without extra hyperparameters.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import auc as sk_auc
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP100 = ROOT / "experiments" / "100_scope_public_benchmarks"
EXP105 = ROOT / "experiments" / "105_libra_public_blind_benchmarks"
for _p in (str(EXP100), str(EXP105)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines100 import OfficialBaselinePolicy, compute_group_avail, groups_to_feat_mask  # noqa: E402
from baselines105 import LIBRASamePredPolicy  # noqa: E402
from libra105 import (  # noqa: E402
    DualScaleCrossResPredictor,
    ExactFunctionalInfluence,
    LIBRAModel,
    LIBRAPolicyNet,
    _sample_random_group_masks,
    _sample_singleton_group_masks,
    calibrate_temperature_on_val,
    eval_metric,
)


@torch.no_grad()
def _populate_exact_q0_table_v11(
    predictor: DualScaleCrossResPredictor,
    policy_net: LIBRAPolicyNet,
    inf_gen: ExactFunctionalInfluence,
    x_tr_s: torch.Tensor,
    x_tr_c: torch.Tensor,
    obs_tok_tr: torch.Tensor,
    m_tr: torch.Tensor,
    mg_av_tr: torch.Tensor,
    g2f: torch.Tensor,
    costs_t: torch.Tensor,
    max_budget: int,
    myopic_only: bool = False,
) -> None:
    """Exact Martingale-Deconfounded empirical Bellman Q_k(emptyset, g) using scale-aligned qk."""
    policy_net.eval()
    device = x_tr_s.device
    n_sub = min(len(x_tr_s), 2048)
    idx = torch.linspace(0, len(x_tr_s) - 1, steps=n_sub, device=device).long()
    xs, xc, ot, md, gav = x_tr_s[idx], x_tr_c[idx], obs_tok_tr[idx], m_tr[idx], mg_av_tr[idx]
    n_groups, n_feat = g2f.shape
    eye_g = torch.eye(n_groups, device=device)

    sum_cnt = gav.sum(dim=0).clamp_min(1.0)
    p1_all = torch.empty((n_sub, n_groups, predictor.out_dim), device=device)
    sum_max_qnext = torch.zeros((max_budget + 1, n_groups), device=device)

    chunk = max(16, 2048 // max(1, n_groups))
    for s in range(0, n_sub, chunk):
        e = min(s + chunk, n_sub)
        b = e - s
        xs_b, xc_b, ot_b, md_b, gav_b = xs[s:e], xc[s:e], ot[s:e], md[s:e], gav[s:e]

        mg1 = eye_g.unsqueeze(0) * gav_b.unsqueeze(1)
        mf1 = (mg1.reshape(b * n_groups, n_groups) @ g2f).clamp(0.0, 1.0)
        ot_rep = ot_b.unsqueeze(1).expand(b, n_groups, n_feat, predictor.tok_dim).reshape(b * n_groups, n_feat, predictor.tok_dim)
        md_rep = md_b.unsqueeze(1).expand(b, n_groups, n_feat).reshape(b * n_groups, n_feat)
        mf1 = mf1 * md_rep

        lg1, hf1 = predictor.forward_from_obs_tokens(ot_rep, mf1, calibrated=True)
        p1 = F.softmax(lg1, dim=-1).view(b, n_groups, -1)
        p1_all[s:e] = p1

        if not myopic_only and max_budget >= 2:
            xs_rep = xs_b.unsqueeze(1).expand(b, n_groups, n_feat).reshape(b * n_groups, n_feat)
            xc_rep = xc_b.unsqueeze(1).expand(b, n_groups, n_feat).reshape(b * n_groups, n_feat)
            raw1 = predictor.encode_raw(xs_rep, xc_rep, mf1)
            p1_flat = p1.reshape(b * n_groups, -1)
            mg1_flat = mg1.reshape(b * n_groups, n_groups)
            elig1 = (1.0 - mg1) * gav_b.unsqueeze(1)
            has_e1 = elig1.max(dim=-1).values > 0.5

            for k_rem in range(2, max_budget + 1):
                _, qk_n = policy_net(raw1, hf1, p1_flat, mg1_flat, rem_steps=k_rem - 1)
                qn = qk_n.view(b, n_groups, n_groups)
                mx = torch.where(
                    has_e1,
                    torch.where(elig1 > 0.5, qn, torch.full_like(qn, -1e9)).max(dim=-1).values,
                    torch.zeros((b, n_groups), device=device),
                )
                sum_max_qnext[k_rem] += (mx * gav_b).sum(dim=0)

    p_bar0 = (p1_all * gav.unsqueeze(-1)).sum(dim=0) / sum_cnt.unsqueeze(-1)
    pb_exp = p_bar0.unsqueeze(0).expand_as(p1_all)
    r1_all = (inf_gen.compute(p1_all, pb_exp, mode="one_step") / costs_t.unsqueeze(0)) * gav
    rt_all = (inf_gen.compute(p1_all, pb_exp, mode="trajectory") / costs_t.unsqueeze(0)) * gav

    policy_net.u1_0_vec.copy_(r1_all.mean(dim=0))
    policy_net.q0_table.zero_()
    mean_rt = rt_all.mean(dim=0)
    policy_net.q0_table[1].copy_(0.5 * mean_rt)
    for k_rem in range(2, max_budget + 1):
        if myopic_only:
            policy_net.q0_table[k_rem].copy_(mean_rt)
        else:
            kf = float(k_rem)
            policy_net.q0_table[k_rem].copy_(((kf - 0.5) / kf) * mean_rt + ((kf - 1.0) / kf) * (sum_max_qnext[k_rem] / float(n_sub)))
    policy_net.has_q0_table.fill_(True)


@torch.no_grad()
def _eval_val_rollout_v11(
    predictor: DualScaleCrossResPredictor,
    policy_net: LIBRAPolicyNet,
    split,
    device: torch.device,
    myopic_only: bool = False,
) -> float:
    agent = LIBRAModel(predictor, policy_net, split.groups, split.costs, split.max_budget, myopic_only=myopic_only)
    xs, xc, md, yv = split.X_val_std.to(device), split.X_val_cdf.to(device), split.M_val.to(device), split.y_val
    n_v, n_feat = xs.shape
    mg_av = compute_group_avail(md, split.groups)
    mg_acq = torch.zeros((n_v, len(split.groups)), device=device)
    mf_acq = torch.zeros_like(md)

    curve = [eval_metric(agent.predict_proba(xs, xc, mf_acq), yv, split.metric)]
    for step in range(split.max_budget):
        sc, _ = agent.score_groups(xs, xc, mf_acq, mg_acq, mg_av, rem_steps=split.max_budget - step)
        elig = (1.0 - mg_acq) * mg_av
        has_e = elig.max(dim=1, keepdim=True).values > 0.5
        safe = torch.where(has_e, sc, (1.0 - mg_acq) * 1e-3 - mg_acq * 1e9)
        mg_acq.scatter_(1, safe.argmax(dim=1, keepdim=True), 1.0)
        mf_acq = groups_to_feat_mask(mg_acq, split.groups, n_feat) * md
        curve.append(eval_metric(agent.predict_proba(xs, xc, mf_acq), yv, split.metric))
    return float(sk_auc(np.arange(split.max_budget + 1), np.asarray(curve)) / split.max_budget)


def fit_libra_v11(
    split,
    seed: int,
    device: torch.device,
    double_q: bool = True,
    hidden_dim: int = 256,
    use_cross: bool = True,
    reward_metric: str | None = None,
    myopic_only: bool = False,
    coadapt: bool = True,
    deconfound: bool = True,
) -> LIBRAModel:
    """Train theory-aligned LIBRA v1.1 on ONLY train + val (strictly allow_test=False compatible!)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    x_tr_s, x_tr_c, y_tr, m_tr = split.X_train_std.to(device), split.X_train_cdf.to(device), split.y_train.to(device), split.M_train.to(device)
    mg_av_tr = compute_group_avail(m_tr, split.groups)
    n_tr, n_feat = x_tr_s.shape
    n_groups = len(split.groups)

    x_va_s, x_va_c, y_va, m_va = split.X_val_std.to(device), split.X_val_cdf.to(device), split.y_val, split.M_val.to(device)
    mg_av_va = compute_group_avail(m_va, split.groups)

    small_n = n_tr < 4000
    bsz_pred = 128 if small_n else (512 if n_tr >= 20000 else 256)
    drop_p = 0.12 if small_n else 0.07

    predictor = DualScaleCrossResPredictor(
        num_con=split.num_con, num_cat=split.num_cat, most_categories=split.most_categories,
        out_dim=split.out_dim, groups=split.groups, hidden_dim=hidden_dim,
        num_blocks=3, dropout=drop_p, use_cross=use_cross,
    ).to(device)

    val_gen = torch.Generator(device="cpu").manual_seed(seed + 313)
    val_masks = [torch.zeros_like(m_va), m_va]
    for frac in (0.15, 0.35, 0.65):
        gm = (torch.rand((len(m_va), n_groups), generator=val_gen) < frac).float().to(device) * mg_av_va
        val_masks.append(groups_to_feat_mask(gm, split.groups, n_feat) * m_va)

    # ---------------- STAGE 1: Train Lossless Predictor ----------------
    epochs_p = 85
    opt_p = torch.optim.AdamW(predictor.parameters(), lr=1.3e-3, weight_decay=3e-4 if small_n else 1.5e-4)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=epochs_p, eta_min=1e-5)
    top_ckpts: list[tuple[float, dict[str, torch.Tensor]]] = []
    best_p_sc, patience_p = -1e9, 22

    for ep in range(1, epochs_p + 1):
        predictor.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz_pred):
            idx = perm[s:s + bsz_pred]
            if len(idx) < 4:
                continue
            xs, xc, y, md, gav = x_tr_s[idx], x_tr_c[idx], y_tr[idx], m_tr[idx], mg_av_tr[idx]
            gm = _sample_random_group_masks(len(idx), n_groups, split.max_budget, gav, device)
            msub = groups_to_feat_mask(gm, split.groups, n_feat) * md
            obs_tok = predictor.precompute_obs_tokens(xs, xc)
            logits_sub, _ = predictor.forward_from_obs_tokens(obs_tok, msub, calibrated=False)
            logits_full, _ = predictor.forward_from_obs_tokens(obs_tok, md, calibrated=False)
            with torch.no_grad():
                p_full = F.softmax(logits_full, dim=-1)
            loss = F.cross_entropy(logits_sub, y) + 0.20 * F.cross_entropy(logits_full, y) + 0.20 * F.kl_div(F.log_softmax(logits_sub, dim=-1), p_full, reduction="batchmean")
            opt_p.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 5.0)
            opt_p.step()
        sched_p.step()

        if ep % 2 == 0 or ep == epochs_p:
            predictor.eval()
            with torch.no_grad():
                sc = float(np.mean([eval_metric(predictor.predict_proba(x_va_s, x_va_c, vm), y_va, split.metric) for vm in val_masks]))
            snap = {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()}
            top_ckpts.append((sc, snap))
            top_ckpts.sort(key=lambda it: it[0], reverse=True)
            top_ckpts = top_ckpts[:3]
            if sc > best_p_sc + 1e-5:
                best_p_sc, patience_p = sc, 22
            else:
                patience_p -= 2
                if patience_p <= 0:
                    break

    avg_st = {
        k: (sum(ck[1][k] for ck in top_ckpts) / float(len(top_ckpts)) if top_ckpts[0][1][k].is_floating_point() else top_ckpts[0][1][k].clone())
        for k in top_ckpts[0][1]
    }
    predictor.load_state_dict(avg_st)
    predictor.eval()

    with torch.no_grad():
        val_logits_cat = torch.cat([predictor.forward_logits(x_va_s, x_va_c, vm, calibrated=False) for vm in val_masks[1:4]], dim=0)
        val_y_cat = y_va.repeat(3)
    predictor.log_temp.fill_(calibrate_temperature_on_val(val_logits_cat, val_y_cat))

    eff_metric = reward_metric if reward_metric is not None else split.metric
    with torch.no_grad():
        n_ref_inf = min(n_tr, 4096)
        gm_half = _sample_random_group_masks(n_ref_inf, n_groups, split.max_budget, mg_av_tr[:n_ref_inf], device)
        mf_half = groups_to_feat_mask(gm_half, split.groups, n_feat) * m_tr[:n_ref_inf]
        p_ref = predictor.predict_proba(x_tr_s[:n_ref_inf], x_tr_c[:n_ref_inf], mf_half)
        obs_tok_tr = torch.cat([predictor.precompute_obs_tokens(x_tr_s[i:i + 2048], x_tr_c[i:i + 2048]) for i in range(0, n_tr, 2048)], dim=0)
    inf_gen = ExactFunctionalInfluence(eff_metric, split.out_dim, p_ref, y_tr[:n_ref_inf])

    # ---------------- STAGE 2: Scale-Aligned Trapezoidal Bellman Policy Net ----------------
    costs_t = torch.tensor(split.costs, dtype=torch.float32, device=device)
    eye_g = torch.eye(n_groups, device=device)
    g2f = torch.zeros((n_groups, n_feat), device=device)
    for gi, cols in enumerate(split.groups):
        g2f[gi, cols] = 1.0

    with torch.no_grad():
        n_cal = min(n_tr, 256)
        ot_c, md_c, gav_c = obs_tok_tr[:n_cal], m_tr[:n_cal], mg_av_tr[:n_cal]
        mg_c = _sample_random_group_masks(n_cal, n_groups, max(1, split.max_budget - 1), gav_c, device)
        mf_c = (mg_c @ g2f).clamp(0.0, 1.0) * md_c
        lgc_old, _ = predictor.forward_from_obs_tokens(ot_c, mf_c, calibrated=True)
        pc_old = F.softmax(lgc_old, dim=-1)
        mgn_c = torch.maximum(mg_c.unsqueeze(1), eye_g.unsqueeze(0)) * gav_c.unsqueeze(1)
        mfn_c = (mgn_c.reshape(n_cal * n_groups, n_groups) @ g2f).clamp(0.0, 1.0) * md_c.unsqueeze(1).expand(n_cal, n_groups, n_feat).reshape(n_cal * n_groups, n_feat)
        lgc_nxt, _ = predictor.forward_from_obs_tokens(
            ot_c.unsqueeze(1).expand(n_cal, n_groups, n_feat, predictor.tok_dim).reshape(n_cal * n_groups, n_feat, predictor.tok_dim),
            mfn_c, calibrated=True,
        )
        pc_nxt = F.softmax(lgc_nxt, dim=-1).view(n_cal, n_groups, split.out_dim)
        el_c = (1.0 - mg_c) * gav_c
        r1_c = inf_gen.compute(pc_nxt, pc_old.unsqueeze(1).expand_as(pc_nxt), mode="one_step") / costs_t.unsqueeze(0)
        rt_c = inf_gen.compute(pc_nxt, pc_old.unsqueeze(1).expand_as(pc_nxt), mode="trajectory") / costs_t.unsqueeze(0)
        el_cnt = el_c.sum().clamp_min(1.0)
        rms_u1 = float(torch.sqrt(((r1_c ** 2) * el_c).sum() / el_cnt).clamp_min(1e-5).item())
        rms_qk = float(torch.sqrt(((rt_c ** 2) * el_c).sum() / el_cnt).clamp_min(1e-5).item())

    policy_net = LIBRAPolicyNet(
        raw_in_dim=predictor.raw_summary_dim, pred_hidden_dim=predictor.hidden_dim,
        out_dim=split.out_dim, num_groups=n_groups, max_budget=split.max_budget, hidden_dim=256,
    ).to(device)
    policy_net.scale_u1.fill_(rms_u1)
    policy_net.scale_qk.fill_(rms_qk)

    target_net = LIBRAPolicyNet(
        raw_in_dim=predictor.raw_summary_dim, pred_hidden_dim=predictor.hidden_dim,
        out_dim=split.out_dim, num_groups=n_groups, max_budget=split.max_budget, hidden_dim=256,
    ).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    has_missing = bool((m_tr < 0.999).any().item()) and deconfound
    bsz_pol = max(32, min(128, 3200 // max(1, n_groups)))
    epochs_q = 36
    steps_per_ep = min(90, max(32, n_tr // bsz_pol))
    opt_q = torch.optim.AdamW(policy_net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=epochs_q, eta_min=2e-5)

    best_q_sc = -1e9
    best_q_st = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}

    for ep in range(1, epochs_q + 1):
        policy_net.train()
        use_onpol = ep >= 4

        for _ in range(steps_per_ep):
            idx = torch.randint(0, n_tr, (bsz_pol,), device=device)
            xs, xc, ot, md, gav = x_tr_s[idx], x_tr_c[idx], obs_tok_tr[idx], m_tr[idx], mg_av_tr[idx]
            b = len(idx)

            with torch.no_grad():
                n_zero = max(2, b // 8)
                n_sing = b // 4
                n_pol = (b // 3) if use_onpol else 0
                n_rand = b - n_zero - n_sing - n_pol

                mg_parts = [
                    torch.zeros((n_zero, n_groups), device=device),
                    _sample_singleton_group_masks(gav[n_zero:n_zero + n_sing], device),
                    _sample_random_group_masks(n_rand, n_groups, max(1, split.max_budget - 1), gav[n_zero + n_sing:n_zero + n_sing + n_rand], device),
                ]
                k_parts = [
                    torch.full((n_zero,), split.max_budget, dtype=torch.long, device=device),
                    torch.full((n_sing,), max(1, split.max_budget - 1), dtype=torch.long, device=device),
                    (split.max_budget - mg_parts[2].sum(dim=1).long()).clamp(1, split.max_budget),
                ]
                if n_pol > 0:
                    sl_p = slice(b - n_pol, b)
                    xs_p, xc_p, ot_p, md_p, gav_p = xs[sl_p], xc[sl_p], ot[sl_p], md[sl_p], gav[sl_p]
                    t_stop = torch.randint(0, split.max_budget, (n_pol,), device=device)
                    mg_p = torch.zeros((n_pol, n_groups), device=device)
                    policy_net.eval()
                    for t in range(int(t_stop.max().item())):
                        active = t < t_stop
                        if not active.any():
                            break
                        mf_t = (mg_p @ g2f).clamp(0.0, 1.0) * md_p
                        raw_t = predictor.encode_raw(xs_p, xc_p, mf_t)
                        lg_t, hf_t = predictor.forward_from_obs_tokens(ot_p, mf_t, calibrated=True)
                        pr_t = F.softmax(lg_t, dim=-1)
                        _, qk_t = policy_net(raw_t, hf_t, pr_t, mg_p, rem_steps=split.max_budget - t)
                        el_t = (1.0 - mg_p) * gav_p
                        eps_m = (torch.rand((n_pol, 1), device=device) < 0.25).float()
                        sc_g = torch.where(el_t > 0.5, qk_t, torch.full_like(qk_t, -1e9))
                        sc_r = torch.rand_like(qk_t) * el_t - 1e9 * (1.0 - el_t)
                        pick = torch.where(eps_m.squeeze(1) > 0.5, sc_r.argmax(dim=1), sc_g.argmax(dim=1))
                        mg_p = (mg_p + F.one_hot(pick, n_groups).float() * active.float().unsqueeze(1) * el_t).clamp(0.0, 1.0)
                    policy_net.train()
                    mg_parts.append(mg_p)
                    k_parts.append((split.max_budget - t_stop).clamp(1, split.max_budget))

                mg_acq = torch.cat(mg_parts, dim=0)
                k_rem = torch.cat(k_parts, dim=0)
                force_k1 = (torch.rand(b, device=device) < 0.20) & (mg_acq.sum(dim=1) >= 1)
                k_rem = torch.where(force_k1, torch.ones_like(k_rem), k_rem)

                mf_cur = (mg_acq @ g2f).clamp(0.0, 1.0) * md
                raw_cur = predictor.encode_raw(xs, xc, mf_cur)
                lg_cur, hf_cur = predictor.forward_from_obs_tokens(ot, mf_cur, calibrated=True)
                p_cur = F.softmax(lg_cur, dim=-1)

                mg_next = torch.maximum(mg_acq.unsqueeze(1), eye_g.unsqueeze(0)) * gav.unsqueeze(1)
                mf_next = (mg_next.reshape(b * n_groups, n_groups) @ g2f).clamp(0.0, 1.0) * md.unsqueeze(1).expand(b, n_groups, n_feat).reshape(b * n_groups, n_feat)
                ot_rep = ot.unsqueeze(1).expand(b, n_groups, n_feat, predictor.tok_dim).reshape(b * n_groups, n_feat, predictor.tok_dim)
                lg_next, hf_next = predictor.forward_from_obs_tokens(ot_rep, mf_next, calibrated=True)
                p_next = F.softmax(lg_next, dim=-1).view(b, n_groups, split.out_dim)

                if not myopic_only:
                    xs_rep = xs.unsqueeze(1).expand(b, n_groups, n_feat).reshape(b * n_groups, n_feat)
                    xc_rep = xc.unsqueeze(1).expand(b, n_groups, n_feat).reshape(b * n_groups, n_feat)
                    raw_next = predictor.encode_raw(xs_rep, xc_rep, mf_next)
                    k_next = (k_rem - 1).clamp_min(1).unsqueeze(1).expand(b, n_groups).reshape(b * n_groups)
                    p_next_flat = p_next.reshape(b * n_groups, split.out_dim)
                    mg_next_flat = mg_next.reshape(b * n_groups, n_groups)
                    # Exact k_rem == 2 scale alignment: always bootstrap qk_tn directly (no 0.5 * u1_tn!)
                    _, qk_tn = target_net(raw_next, hf_next, p_next_flat, mg_next_flat, rem_steps=k_next)
                    q_tgt = qk_tn.view(b, n_groups, n_groups)
                    elig_next = (1.0 - mg_next) * gav.unsqueeze(1)
                    has_en = elig_next.max(dim=-1).values > 0.5
                    if double_q:
                        was_tr = policy_net.training
                        policy_net.eval()
                        _, qk_onl = policy_net(raw_next, hf_next, p_next_flat, mg_next_flat, rem_steps=k_next)
                        if was_tr:
                            policy_net.train()
                        q_onl = qk_onl.view(b, n_groups, n_groups)
                        g_star = torch.where(elig_next > 0.5, q_onl, torch.full_like(q_onl, -1e9)).argmax(dim=-1, keepdim=True)
                        picked_q = torch.gather(q_tgt, -1, g_star).squeeze(-1)
                        max_q_next = torch.where(has_en, picked_q, torch.zeros((b, n_groups), device=device))
                    else:
                        max_q_next = torch.where(
                            has_en,
                            torch.where(elig_next > 0.5, q_tgt, torch.full_like(q_tgt, -1e9)).max(dim=-1).values,
                            torch.zeros((b, n_groups), device=device),
                        )

            elig_cur = (1.0 - mg_acq) * gav
            denom = elig_cur.sum().clamp_min(1.0)
            pred_u1, pred_qk, log_pbar = policy_net.forward_with_pbar(raw_cur, hf_cur, p_cur, mg_acq, rem_steps=k_rem)
            l_pbar = (-(p_next.detach() * log_pbar).sum(dim=-1) * elig_cur).sum() / denom

            with torch.no_grad():
                if has_missing and ep >= 2:
                    _, _, log_pb_ref = target_net.forward_with_pbar(raw_cur, hf_cur, p_cur, mg_acq, rem_steps=k_rem)
                    p_base = log_pb_ref.exp()
                else:
                    p_base = p_cur.unsqueeze(1).expand_as(p_next)

                r_1step = (inf_gen.compute(p_next, p_base, mode="one_step") / costs_t.unsqueeze(0)) * gav
                r_traj = (inf_gen.compute(p_next, p_base, mode="trajectory") / costs_t.unsqueeze(0)) * gav
                if myopic_only:
                    y_qk = r_traj
                else:
                    kf = k_rem.float().unsqueeze(1)
                    y_qk = torch.where((k_rem == 1).view(b, 1), 0.5 * r_traj, ((kf - 0.5) / kf) * r_traj + ((kf - 1.0) / kf) * (max_q_next * gav))

            unacq = 1.0 - mg_acq
            denom_u = unacq.sum().clamp_min(1.0)
            loss_q = ((((pred_u1 - r_1step) / rms_u1) ** 2) * unacq).sum() / denom_u + ((((pred_qk - y_qk) / rms_qk) ** 2) * unacq).sum() / denom_u + 0.5 * l_pbar

            opt_q.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 5.0)
            opt_q.step()
            with torch.no_grad():
                for pt, pp in zip(target_net.parameters(), policy_net.parameters()):
                    pt.data.mul_(0.92).add_(pp.data, alpha=0.08)

        sched_q.step()
        if ep >= 6 and (ep % 3 == 0 or ep == epochs_q):
            _populate_exact_q0_table_v11(
                predictor, policy_net, inf_gen, x_tr_s, x_tr_c, obs_tok_tr, m_tr, mg_av_tr,
                g2f, costs_t, split.max_budget, myopic_only=myopic_only,
            )
            v_roll = _eval_val_rollout_v11(predictor, policy_net, split, device, myopic_only=myopic_only)
            if v_roll > best_q_sc + 1e-5:
                best_q_sc = v_roll
                best_q_st = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}

    policy_net.load_state_dict(best_q_st)
    policy_net.eval()

    # ---------------- STAGE 3: Predictor Trajectory Co-Adaptation ----------------
    if coadapt:
        best_coadapt_sc = _eval_val_rollout_v11(predictor, policy_net, split, device, myopic_only=myopic_only)
        best_pred_st = {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()}
        opt_ca = torch.optim.AdamW(predictor.parameters(), lr=2.5e-4, weight_decay=2e-4)

        for _ in range(1, 9):
            perm = torch.randperm(n_tr, device=device)
            for s in range(0, n_tr, bsz_pred):
                idx = perm[s:s + bsz_pred]
                if len(idx) < 4:
                    continue
                xs, xc, y, md, gav = x_tr_s[idx], x_tr_c[idx], y_tr[idx], m_tr[idx], mg_av_tr[idx]
                b = len(idx)
                n_pol = b // 2

                with torch.no_grad():
                    predictor.eval()
                    ot_sub = predictor.precompute_obs_tokens(xs[:n_pol], xc[:n_pol])
                    t_stop = torch.randint(1, split.max_budget + 1, (n_pol,), device=device)
                    mg_p = torch.zeros((n_pol, n_groups), device=device)
                    for t in range(int(t_stop.max().item())):
                        act = t < t_stop
                        mf_t = (mg_p @ g2f).clamp(0.0, 1.0) * md[:n_pol]
                        if t == 0 and bool(policy_net.has_q0_table.item()):
                            qk_t = (policy_net.u1_0_vec if (split.max_budget == 1 or myopic_only) else policy_net.q0_table[split.max_budget]).unsqueeze(0).expand(n_pol, -1)
                        else:
                            raw_t = predictor.encode_raw(xs[:n_pol], xc[:n_pol], mf_t)
                            lg_t, hf_t = predictor.forward_from_obs_tokens(ot_sub, mf_t, calibrated=True)
                            _, qk_t = policy_net(raw_t, hf_t, F.softmax(lg_t, dim=-1), mg_p, rem_steps=split.max_budget - t)
                        el_t = (1.0 - mg_p) * gav[:n_pol]
                        pk = torch.where(el_t > 0.5, qk_t, torch.full_like(qk_t, -1e9)).argmax(dim=1)
                        mg_p = (mg_p + F.one_hot(pk, n_groups).float() * act.float().unsqueeze(1) * el_t).clamp(0.0, 1.0)
                    mg_r = _sample_random_group_masks(b - n_pol, n_groups, split.max_budget, gav[n_pol:], device)
                    mf_mix = (torch.cat([mg_p, mg_r], dim=0) @ g2f).clamp(0.0, 1.0) * md

                predictor.train()
                loss_ca = F.cross_entropy(predictor.forward_logits(xs, xc, mf_mix, calibrated=False), y)
                opt_ca.zero_grad(set_to_none=True)
                loss_ca.backward()
                torch.nn.utils.clip_grad_norm_(predictor.parameters(), 5.0)
                opt_ca.step()

            predictor.eval()
            with torch.no_grad():
                val_lg = torch.cat([predictor.forward_logits(x_va_s, x_va_c, vm, calibrated=False) for vm in val_masks[1:4]], dim=0)
                obs_tok_tr = torch.cat([predictor.precompute_obs_tokens(x_tr_s[i:i + 2048], x_tr_c[i:i + 2048]) for i in range(0, n_tr, 2048)], dim=0)
            predictor.log_temp.fill_(calibrate_temperature_on_val(val_lg, val_y_cat))
            _populate_exact_q0_table_v11(
                predictor, policy_net, inf_gen, x_tr_s, x_tr_c, obs_tok_tr, m_tr, mg_av_tr,
                g2f, costs_t, split.max_budget, myopic_only=myopic_only,
            )
            sc_ca = _eval_val_rollout_v11(predictor, policy_net, split, device, myopic_only=myopic_only)
            if sc_ca > best_coadapt_sc + 1e-5:
                best_coadapt_sc = sc_ca
                best_pred_st = {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()}

        predictor.load_state_dict(best_pred_st)
        predictor.eval()
        with torch.no_grad():
            obs_tok_tr = torch.cat([predictor.precompute_obs_tokens(x_tr_s[i:i + 2048], x_tr_c[i:i + 2048]) for i in range(0, n_tr, 2048)], dim=0)
        _populate_exact_q0_table_v11(
            predictor, policy_net, inf_gen, x_tr_s, x_tr_c, obs_tok_tr, m_tr, mg_av_tr,
            g2f, costs_t, split.max_budget, myopic_only=myopic_only,
        )

    return LIBRAModel(predictor, policy_net, split.groups, split.costs, split.max_budget, myopic_only=myopic_only)


def fit_libra_same_pred_v11(
    base_fixed: OfficialBaselinePolicy,
    split,
    seed: int,
    double_q: bool = True,
) -> LIBRASamePredPolicy:
    """Scale-aligned + Double-Q LIBRA Stage-2 PolicyNet trained directly on frozen FixedMLP."""
    device = base_fixed.model.device
    fmodel = base_fixed.model.eval()
    torch.manual_seed(seed + 707)
    np.random.seed(seed + 707)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 707)

    x_tr, y_tr, m_tr = split.X_train_std.to(device), split.y_train.to(device), split.M_train.to(device)
    mg_av_tr = compute_group_avail(m_tr, split.groups)
    n_tr, n_feat = x_tr.shape
    n_groups = len(split.groups)

    with torch.no_grad():
        n_ref = min(n_tr, 4096)
        gm_h = _sample_random_group_masks(n_ref, n_groups, split.max_budget, mg_av_tr[:n_ref], device)
        mf_h = groups_to_feat_mask(gm_h, split.groups, n_feat) * m_tr[:n_ref]
        p_ref = fmodel.predict(x_tr[:n_ref], mf_h)
    inf_gen = ExactFunctionalInfluence(split.metric, split.out_dim, p_ref, y_tr[:n_ref])

    costs_t = torch.tensor(split.costs, dtype=torch.float32, device=device)
    eye_g = torch.eye(n_groups, device=device)
    g2f = torch.zeros((n_groups, n_feat), device=device)
    for gi, cols in enumerate(split.groups):
        g2f[gi, cols] = 1.0

    with torch.no_grad():
        n_cal = min(n_tr, 256)
        xs_c, md_c, gav_c = x_tr[:n_cal], m_tr[:n_cal], mg_av_tr[:n_cal]
        mg_c = _sample_random_group_masks(n_cal, n_groups, max(1, split.max_budget - 1), gav_c, device)
        mf_c = (mg_c @ g2f).clamp(0.0, 1.0) * md_c
        pc_old = fmodel.predict(xs_c, mf_c)
        mgn_c = torch.maximum(mg_c.unsqueeze(1), eye_g.unsqueeze(0)) * gav_c.unsqueeze(1)
        mfn_c = (mgn_c.reshape(n_cal * n_groups, n_groups) @ g2f).clamp(0.0, 1.0) * md_c.unsqueeze(1).expand(n_cal, n_groups, n_feat).reshape(n_cal * n_groups, n_feat)
        pc_nxt = fmodel.predict(xs_c.unsqueeze(1).expand(n_cal, n_groups, n_feat).reshape(n_cal * n_groups, n_feat), mfn_c).view(n_cal, n_groups, split.out_dim)
        el_c = (1.0 - mg_c) * gav_c
        r1_c = inf_gen.compute(pc_nxt, pc_old.unsqueeze(1).expand_as(pc_nxt), mode="one_step") / costs_t.unsqueeze(0)
        rt_c = inf_gen.compute(pc_nxt, pc_old.unsqueeze(1).expand_as(pc_nxt), mode="trajectory") / costs_t.unsqueeze(0)
        el_cnt = el_c.sum().clamp_min(1.0)
        rms_u1 = float(torch.sqrt(((r1_c ** 2) * el_c).sum() / el_cnt).clamp_min(1e-5).item())
        rms_qk = float(torch.sqrt(((rt_c ** 2) * el_c).sum() / el_cnt).clamp_min(1e-5).item())

    policy_net = LIBRAPolicyNet(
        raw_in_dim=fmodel.in_dim, pred_hidden_dim=0, out_dim=split.out_dim,
        num_groups=n_groups, max_budget=split.max_budget, hidden_dim=256,
    ).to(device)
    policy_net.scale_u1.fill_(rms_u1)
    policy_net.scale_qk.fill_(rms_qk)

    target_net = LIBRAPolicyNet(
        raw_in_dim=fmodel.in_dim, pred_hidden_dim=0, out_dim=split.out_dim,
        num_groups=n_groups, max_budget=split.max_budget, hidden_dim=256,
    ).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    has_missing = bool((m_tr < 0.999).any().item())
    bsz_pol = max(32, min(128, 3200 // max(1, n_groups)))
    epochs_q = 32
    steps_per_ep = min(80, max(28, n_tr // bsz_pol))
    opt_q = torch.optim.AdamW(policy_net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=epochs_q, eta_min=2e-5)

    def populate_q0() -> None:
        policy_net.eval()
        n_sub = min(n_tr, 2048)
        idx0 = torch.linspace(0, n_tr - 1, steps=n_sub, device=device).long()
        xs0, md0, gav0 = x_tr[idx0], m_tr[idx0], mg_av_tr[idx0]
        sum_cnt = gav0.sum(dim=0).clamp_min(1.0)
        p1_all = torch.empty((n_sub, n_groups, split.out_dim), device=device)
        sum_mx = torch.zeros((split.max_budget + 1, n_groups), device=device)
        ck = max(16, 2048 // max(1, n_groups))
        for s0 in range(0, n_sub, ck):
            e0 = min(s0 + ck, n_sub)
            b0 = e0 - s0
            mg1 = eye_g.unsqueeze(0) * gav0[s0:e0].unsqueeze(1)
            mf1 = (mg1.reshape(b0 * n_groups, n_groups) @ g2f).clamp(0.0, 1.0) * md0[s0:e0].unsqueeze(1).expand(b0, n_groups, n_feat).reshape(b0 * n_groups, n_feat)
            xs_r = xs0[s0:e0].unsqueeze(1).expand(b0, n_groups, n_feat).reshape(b0 * n_groups, n_feat)
            inp1 = fmodel.input_layer(xs_r, mf1)
            p1 = F.softmax(fmodel.predictor(inp1), dim=-1).view(b0, n_groups, -1)
            p1_all[s0:e0] = p1
            if split.max_budget >= 2:
                el1 = (1.0 - mg1) * gav0[s0:e0].unsqueeze(1)
                he1 = el1.max(dim=-1).values > 0.5
                p1_f = p1.reshape(b0 * n_groups, -1)
                mg1_f = mg1.reshape(b0 * n_groups, n_groups)
                for kr in range(2, split.max_budget + 1):
                    _, qk_n = policy_net(inp1, inp1[:, :0], p1_f, mg1_f, rem_steps=kr - 1)
                    qn = qk_n.view(b0, n_groups, n_groups)
                    mx = torch.where(he1, torch.where(el1 > 0.5, qn, torch.full_like(qn, -1e9)).max(dim=-1).values, torch.zeros((b0, n_groups), device=device))
                    sum_mx[kr] += (mx * gav0[s0:e0]).sum(dim=0)
        p_bar0 = (p1_all * gav0.unsqueeze(-1)).sum(dim=0) / sum_cnt.unsqueeze(-1)
        pb_e = p_bar0.unsqueeze(0).expand_as(p1_all)
        mu1 = ((inf_gen.compute(p1_all, pb_e, mode="one_step") / costs_t.unsqueeze(0)) * gav0).mean(dim=0)
        mrt = ((inf_gen.compute(p1_all, pb_e, mode="trajectory") / costs_t.unsqueeze(0)) * gav0).mean(dim=0)
        policy_net.u1_0_vec.copy_(mu1)
        policy_net.q0_table.zero_()
        policy_net.q0_table[1].copy_(0.5 * mrt)
        for kr in range(2, split.max_budget + 1):
            kf = float(kr)
            policy_net.q0_table[kr].copy_(((kf - 0.5) / kf) * mrt + ((kf - 1.0) / kf) * (sum_mx[kr] / float(n_sub)))
        policy_net.has_q0_table.fill_(True)

    pol = LIBRASamePredPolicy(base_fixed, policy_net, split)
    x_va, m_va = split.X_val_std.to(device), split.M_val.to(device)
    mg_av_va = compute_group_avail(m_va, split.groups)
    best_sc = -1e9
    best_st = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}

    for ep in range(1, epochs_q + 1):
        policy_net.train()
        use_onpol = ep >= 4
        for _ in range(steps_per_ep):
            idx = torch.randint(0, n_tr, (bsz_pol,), device=device)
            xs, md, gav = x_tr[idx], m_tr[idx], mg_av_tr[idx]
            b = len(idx)
            with torch.no_grad():
                n_zero = max(2, b // 8)
                n_sing = b // 4
                n_pol = (b // 3) if use_onpol else 0
                n_rand = b - n_zero - n_sing - n_pol
                mg_parts = [
                    torch.zeros((n_zero, n_groups), device=device),
                    _sample_singleton_group_masks(gav[n_zero:n_zero + n_sing], device),
                    _sample_random_group_masks(n_rand, n_groups, max(1, split.max_budget - 1), gav[n_zero + n_sing:n_zero + n_sing + n_rand], device),
                ]
                k_parts = [
                    torch.full((n_zero,), split.max_budget, dtype=torch.long, device=device),
                    torch.full((n_sing,), max(1, split.max_budget - 1), dtype=torch.long, device=device),
                    (split.max_budget - mg_parts[2].sum(dim=1).long()).clamp(1, split.max_budget),
                ]
                if n_pol > 0:
                    sl_p = slice(b - n_pol, b)
                    xs_p, md_p, gav_p = xs[sl_p], md[sl_p], gav[sl_p]
                    t_stop = torch.randint(0, split.max_budget, (n_pol,), device=device)
                    mg_p = torch.zeros((n_pol, n_groups), device=device)
                    policy_net.eval()
                    for t in range(int(t_stop.max().item())):
                        act = t < t_stop
                        mf_t = (mg_p @ g2f).clamp(0.0, 1.0) * md_p
                        inp_t = fmodel.input_layer(xs_p, mf_t)
                        pr_t = F.softmax(fmodel.predictor(inp_t), dim=-1)
                        _, qk_t = policy_net(inp_t, inp_t[:, :0], pr_t, mg_p, rem_steps=split.max_budget - t)
                        el_t = (1.0 - mg_p) * gav_p
                        eps_m = (torch.rand((n_pol, 1), device=device) < 0.25).float()
                        sc_g = torch.where(el_t > 0.5, qk_t, torch.full_like(qk_t, -1e9))
                        sc_r = torch.rand_like(qk_t) * el_t - 1e9 * (1.0 - el_t)
                        pick = torch.where(eps_m.squeeze(1) > 0.5, sc_r.argmax(dim=1), sc_g.argmax(dim=1))
                        mg_p = (mg_p + F.one_hot(pick, n_groups).float() * act.float().unsqueeze(1) * el_t).clamp(0.0, 1.0)
                    policy_net.train()
                    mg_parts.append(mg_p)
                    k_parts.append((split.max_budget - t_stop).clamp(1, split.max_budget))

                mg_acq = torch.cat(mg_parts, dim=0)
                k_rem = torch.cat(k_parts, dim=0)
                force_k1 = (torch.rand(b, device=device) < 0.20) & (mg_acq.sum(dim=1) >= 1)
                k_rem = torch.where(force_k1, torch.ones_like(k_rem), k_rem)

                mf_cur = (mg_acq @ g2f).clamp(0.0, 1.0) * md
                inp_cur = fmodel.input_layer(xs, mf_cur)
                p_cur = F.softmax(fmodel.predictor(inp_cur), dim=-1)

                mg_next = torch.maximum(mg_acq.unsqueeze(1), eye_g.unsqueeze(0)) * gav.unsqueeze(1)
                mf_next = (mg_next.reshape(b * n_groups, n_groups) @ g2f).clamp(0.0, 1.0) * md.unsqueeze(1).expand(b, n_groups, n_feat).reshape(b * n_groups, n_feat)
                inp_next = fmodel.input_layer(xs.unsqueeze(1).expand(b, n_groups, n_feat).reshape(b * n_groups, n_feat), mf_next)
                p_next = F.softmax(fmodel.predictor(inp_next), dim=-1).view(b, n_groups, split.out_dim)

                k_next = (k_rem - 1).clamp_min(1).unsqueeze(1).expand(b, n_groups).reshape(b * n_groups)
                p_nf, mg_nf = p_next.reshape(b * n_groups, split.out_dim), mg_next.reshape(b * n_groups, n_groups)
                _, qk_tn = target_net(inp_next, inp_next[:, :0], p_nf, mg_nf, rem_steps=k_next)
                q_tgt = qk_tn.view(b, n_groups, n_groups)
                el_n = (1.0 - mg_next) * gav.unsqueeze(1)
                he_n = el_n.max(dim=-1).values > 0.5
                if double_q:
                    was_tr = policy_net.training
                    policy_net.eval()
                    _, qk_onl = policy_net(inp_next, inp_next[:, :0], p_nf, mg_nf, rem_steps=k_next)
                    if was_tr:
                        policy_net.train()
                    q_onl = qk_onl.view(b, n_groups, n_groups)
                    g_star = torch.where(el_n > 0.5, q_onl, torch.full_like(q_onl, -1e9)).argmax(dim=-1, keepdim=True)
                    mx_qn = torch.where(he_n, torch.gather(q_tgt, -1, g_star).squeeze(-1), torch.zeros((b, n_groups), device=device))
                else:
                    mx_qn = torch.where(he_n, torch.where(el_n > 0.5, q_tgt, torch.full_like(q_tgt, -1e9)).max(dim=-1).values, torch.zeros((b, n_groups), device=device))

            el_c = (1.0 - mg_acq) * gav
            denom = el_c.sum().clamp_min(1.0)
            pred_u1, pred_qk, log_pbar = policy_net.forward_with_pbar(inp_cur, inp_cur[:, :0], p_cur, mg_acq, rem_steps=k_rem)
            l_pbar = (-(p_next.detach() * log_pbar).sum(dim=-1) * el_c).sum() / denom

            with torch.no_grad():
                if has_missing and ep >= 2:
                    _, _, log_pb_ref = target_net.forward_with_pbar(inp_cur, inp_cur[:, :0], p_cur, mg_acq, rem_steps=k_rem)
                    p_base = log_pb_ref.exp()
                else:
                    p_base = p_cur.unsqueeze(1).expand_as(p_next)
                r_1step = (inf_gen.compute(p_next, p_base, mode="one_step") / costs_t.unsqueeze(0)) * gav
                r_traj = (inf_gen.compute(p_next, p_base, mode="trajectory") / costs_t.unsqueeze(0)) * gav
                kf = k_rem.float().unsqueeze(1)
                y_qk = torch.where((k_rem == 1).view(b, 1), 0.5 * r_traj, ((kf - 0.5) / kf) * r_traj + ((kf - 1.0) / kf) * (mx_qn * gav))

            unacq = 1.0 - mg_acq
            denom_u = unacq.sum().clamp_min(1.0)
            loss_q = ((((pred_u1 - r_1step) / rms_u1) ** 2) * unacq).sum() / denom_u + ((((pred_qk - y_qk) / rms_qk) ** 2) * unacq).sum() / denom_u + 0.5 * l_pbar
            opt_q.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 5.0)
            opt_q.step()
            with torch.no_grad():
                for pt, pp in zip(target_net.parameters(), policy_net.parameters()):
                    pt.data.mul_(0.92).add_(pp.data, alpha=0.08)

        sched_q.step()
        if ep >= 6 and (ep % 4 == 0 or ep == epochs_q):
            with torch.no_grad():
                populate_q0()
                mg_v = torch.zeros((len(x_va), n_groups), device=device)
                mf_v = torch.zeros_like(m_va)
                cv = [eval_metric(pol.predict_proba(x_va, x_va, mf_v), split.y_val, split.metric)]
                for st in range(split.max_budget):
                    sc_v, _ = pol.score_groups(x_va, x_va, mf_v, mg_v, mg_av_va, rem_steps=split.max_budget - st)
                    el_v = (1.0 - mg_v) * mg_av_va
                    he_v = el_v.max(dim=1, keepdim=True).values > 0.5
                    sf_v = torch.where(he_v, sc_v, (1.0 - mg_v) * 1e-3 - mg_v * 1e9)
                    mg_v.scatter_(1, sf_v.argmax(dim=1, keepdim=True), 1.0)
                    mf_v = groups_to_feat_mask(mg_v, split.groups, n_feat) * m_va
                    cv.append(eval_metric(pol.predict_proba(x_va, x_va, mf_v), split.y_val, split.metric))
                va_auc = float(sk_auc(np.arange(split.max_budget + 1), np.asarray(cv)) / split.max_budget)
                if va_auc > best_sc + 1e-5:
                    best_sc = va_auc
                    best_st = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}

    policy_net.load_state_dict(best_st)
    policy_net.eval()
    return pol
