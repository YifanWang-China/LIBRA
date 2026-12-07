"""Controlled Causal MNAR Intervention Benchmark (World A Observational vs World B Interventional).

Demonstrates Theorem 1A/1B (Martingale-Deconfounded Hajek-Bregman Decomposition):
  - Free baseline X_0 in R^4, G=8 candidate diagnostic panels:
      Panels 0..1: True diagnostic (causal on Y; ~65% observational availability, near-independent of Z).
      Panels 2..3: Spurious confounded noise (X_g _|_ Y | Z, but P(M_g=1 | Z) = sigmoid(alpha*Z - 0.2)).
      Panels 4..7: Pure MCAR noise (P(M_g=1) = 0.65).
  - Compares observational retrospective replay (World A) vs prospective interventional deployment
    do(acquire g) (World B, evaluated by an independent clean complete-data reference predictor).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import auc as sk_auc, roc_auc_score
import torch
import torch.nn.functional as F

from libra.core import (
    DualScaleCrossResPredictor,
    ExactFunctionalInfluence,
    LIBRAPolicyNet,
    calibrate_temperature_on_val,
    eval_metric,
)
from libra.datasets import DATA_DIR, _fit_transforms


@dataclass
class CausalMNARBenchmark:
    name: str
    alpha: float
    seed: int
    metric: str
    num_free: int
    num_total: int
    num_groups: int
    groups: tuple[tuple[int, ...], ...]
    costs: np.ndarray
    max_budget: int
    true_diag_groups: tuple[int, ...]
    spurious_groups: tuple[int, ...]
    X_train_std: torch.Tensor
    X_val_std: torch.Tensor
    X_train_cdf: torch.Tensor
    X_val_cdf: torch.Tensor
    M_train_obs: torch.Tensor
    M_val_obs: torch.Tensor
    y_train: torch.Tensor
    y_val: torch.Tensor
    X_test_obs_std: torch.Tensor
    X_test_obs_cdf: torch.Tensor
    M_test_obs: torch.Tensor
    X_test_true_std: torch.Tensor
    X_test_true_cdf: torch.Tensor
    M_test_do: torch.Tensor
    y_test: torch.Tensor
    X_clean_train_std: torch.Tensor
    X_clean_val_std: torch.Tensor
    X_clean_test_std: torch.Tensor
    X_clean_train_cdf: torch.Tensor
    X_clean_val_cdf: torch.Tensor
    X_clean_test_cdf: torch.Tensor
    M_clean_train: torch.Tensor
    M_clean_val: torch.Tensor


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def make_synthetic_mnar_ehr(
    alpha: float = 3.0,
    seed: int = 0,
    n_train: int = 6000,
    n_val: int = 2000,
    n_test: int = 4000,
) -> CausalMNARBenchmark:
    """Synthetic Causal MNAR EHR with latent confounder Z, free baseline X_0, and 8 labs."""
    rng = np.random.default_rng(108000 + int(round(alpha * 100)) + 97 * seed)
    n_tot = n_train + n_val + n_test

    z = rng.normal(size=n_tot).astype(np.float32)
    x_free = rng.normal(size=(n_tot, 4)).astype(np.float32)
    x_panels = rng.normal(size=(n_tot, 8)).astype(np.float32)
    x_full = np.concatenate([x_free, x_panels], axis=1).astype(np.float32)

    logit_y = (
        0.5 * x_free[:, 0]
        - 0.5 * x_free[:, 1]
        + 1.6 * x_panels[:, 0]
        - 1.5 * x_panels[:, 1]
        + 1.8 * z
    )
    y_np = rng.binomial(1, _sigmoid(logit_y)).astype(np.int64)

    m_obs = np.ones((n_tot, 12), dtype=np.float32)
    for col in (4, 5):
        m_obs[:, col] = rng.binomial(1, _sigmoid(0.6 + 0.1 * z)).astype(np.float32)
    for col in (6, 7):
        m_obs[:, col] = rng.binomial(1, _sigmoid(alpha * z - 0.2)).astype(np.float32)
    for col in (8, 9, 10, 11):
        m_obs[:, col] = rng.binomial(1, 0.65, size=n_tot).astype(np.float32)

    X_true = torch.from_numpy(x_full)
    M_obs = torch.from_numpy(m_obs)
    X_obs = X_true * M_obs
    Y = torch.from_numpy(y_np)

    tr, va, te = slice(0, n_train), slice(n_train, n_train + n_val), slice(n_train + n_val, n_tot)
    s_tr, s_va, s_te_obs, c_tr, c_va, c_te_obs = _fit_transforms(
        X_obs[tr], X_obs[va], X_obs[te],
        M_obs[tr], M_obs[va], M_obs[te],
        num_con=12, num_cat=0, seed=5000 + seed,
    )
    M_do_all = torch.ones_like(X_true)
    _, _, s_te_true, _, _, c_te_true = _fit_transforms(
        X_obs[tr], X_obs[va], X_true[te],
        M_obs[tr], M_obs[va], M_do_all[te],
        num_con=12, num_cat=0, seed=5000 + seed,
    )
    sc_tr, sc_va, sc_te, cc_tr, cc_va, cc_te = _fit_transforms(
        X_true[tr], X_true[va], X_true[te],
        M_do_all[tr], M_do_all[va], M_do_all[te],
        num_con=12, num_cat=0, seed=5000 + seed,
    )

    groups = tuple((j,) for j in range(4, 12))
    return CausalMNARBenchmark(
        name=f"synth_mnar_a{alpha:.1f}",
        alpha=float(alpha),
        seed=seed,
        metric="auroc",
        num_free=4,
        num_total=12,
        num_groups=8,
        groups=groups,
        costs=np.ones(8, dtype=np.float32),
        max_budget=2,
        true_diag_groups=(0, 1),
        spurious_groups=(2, 3),
        X_train_std=s_tr,
        X_val_std=s_va,
        X_train_cdf=c_tr,
        X_val_cdf=c_va,
        M_train_obs=M_obs[tr],
        M_val_obs=M_obs[va],
        y_train=Y[tr],
        y_val=Y[va],
        X_test_obs_std=s_te_obs,
        X_test_obs_cdf=c_te_obs,
        M_test_obs=M_obs[te],
        X_test_true_std=s_te_true,
        X_test_true_cdf=c_te_true,
        M_test_do=M_do_all[te],
        y_test=Y[te],
        X_clean_train_std=sc_tr,
        X_clean_val_std=sc_va,
        X_clean_test_std=sc_te,
        X_clean_train_cdf=cc_tr,
        X_clean_val_cdf=cc_va,
        X_clean_test_cdf=cc_te,
        M_clean_train=M_do_all[tr],
        M_clean_val=M_do_all[va],
    )


def make_physionet_semisynth_mnar(
    seed: int = 5,
    data_dir: Path | None = None,
) -> CausalMNARBenchmark:
    """Semi-synthetic PhysioNet 2012 MNAR benchmark (41 real ICU labs + 2 confounded decoys, alpha=3.47)."""
    ddir = data_dir or DATA_DIR
    npz = np.load(ddir / "physionet2012.npz")
    X_raw, M_raw, y_raw = npz["X"].astype(np.float32), npz["M"].astype(np.float32), npz["y"].astype(np.int64)
    rng_split = np.random.default_rng(2012 + 100 * seed)
    perm = rng_split.permutation(len(X_raw))
    X_raw, M_raw, y_raw = X_raw[perm], M_raw[perm], y_raw[perm]

    rng_dec = np.random.default_rng(108900 + 97 * seed)
    n_tot = len(X_raw)
    decoys = rng_dec.normal(size=(n_tot, 2)).astype(np.float32)
    p_dec = np.where(y_raw == 1, 0.85, 0.15)
    m_dec = np.stack([rng_dec.binomial(1, p_dec), rng_dec.binomial(1, p_dec)], axis=1).astype(np.float32)

    X_true = torch.from_numpy(np.concatenate([X_raw, decoys], axis=1))
    M_obs = torch.from_numpy(np.concatenate([M_raw, m_dec], axis=1))
    M_do = torch.from_numpy(np.concatenate([M_raw, np.ones_like(m_dec)], axis=1))
    X_obs = X_true * M_obs
    Y = torch.from_numpy(y_raw)

    n_tr, n_va = int(0.6 * n_tot), int(0.2 * n_tot)
    tr, va, te = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, n_tot)
    n_feat = X_true.shape[1]

    s_tr, s_va, s_te_obs, c_tr, c_va, c_te_obs = _fit_transforms(
        X_obs[tr], X_obs[va], X_obs[te], M_obs[tr], M_obs[va], M_obs[te],
        num_con=n_feat, num_cat=0, seed=2012 + seed, size_normal=1e-5, ratio_uniform=0.05,
    )
    _, _, s_te_true, _, _, c_te_true = _fit_transforms(
        X_obs[tr], X_obs[va], X_true[te], M_obs[tr], M_obs[va], M_do[te],
        num_con=n_feat, num_cat=0, seed=2012 + seed, size_normal=1e-5, ratio_uniform=0.05,
    )
    sc_tr, sc_va, sc_te, cc_tr, cc_va, cc_te = _fit_transforms(
        X_true[tr], X_true[va], X_true[te], M_do[tr], M_do[va], M_do[te],
        num_con=n_feat, num_cat=0, seed=2012 + seed, size_normal=1e-5, ratio_uniform=0.05,
    )

    groups = tuple((j,) for j in range(n_feat))
    return CausalMNARBenchmark(
        name="physionet_semisynth_mnar",
        alpha=3.47,
        seed=seed,
        metric="auroc",
        num_free=0,
        num_total=n_feat,
        num_groups=n_feat,
        groups=groups,
        costs=np.ones(n_feat, dtype=np.float32),
        max_budget=15,
        true_diag_groups=tuple(range(n_feat - 2)),
        spurious_groups=(n_feat - 2, n_feat - 1),
        X_train_std=s_tr,
        X_val_std=s_va,
        X_train_cdf=c_tr,
        X_val_cdf=c_va,
        M_train_obs=M_obs[tr],
        M_val_obs=M_obs[va],
        y_train=Y[tr],
        y_val=Y[va],
        X_test_obs_std=s_te_obs,
        X_test_obs_cdf=c_te_obs,
        M_test_obs=M_obs[te],
        X_test_true_std=s_te_true,
        X_test_true_cdf=c_te_true,
        M_test_do=M_do[te],
        y_test=Y[te],
        X_clean_train_std=sc_tr,
        X_clean_val_std=sc_va,
        X_clean_test_std=sc_te,
        X_clean_train_cdf=cc_tr,
        X_clean_val_cdf=cc_va,
        X_clean_test_cdf=cc_te,
        M_clean_train=M_do[tr],
        M_clean_val=M_do[va],
    )


def _acq_to_feat_mask(gm: torch.Tensor, m_data: torch.Tensor, bm: CausalMNARBenchmark) -> torch.Tensor:
    mf = torch.zeros_like(m_data)
    if bm.num_free > 0:
        mf[:, :bm.num_free] = m_data[:, :bm.num_free]
    for gi, cols in enumerate(bm.groups):
        mf[:, cols] = gm[:, gi:gi + 1] * m_data[:, cols]
    return mf


def _avail_groups(m_data: torch.Tensor, bm: CausalMNARBenchmark) -> torch.Tensor:
    return torch.stack([(m_data[:, cols].max(dim=1).values > 0.5).float() for cols in bm.groups], dim=1)


def _sample_masks(gav: torch.Tensor, max_b: int, device: torch.device) -> torch.Tensor:
    b, ng = gav.shape
    n1 = b // 2
    n2 = b - n1
    gm1 = (torch.rand((n1, ng), device=device) < torch.rand((n1, 1), device=device)).float()
    hi = min(ng, max_b + 1)
    ks = torch.randint(0, hi + 1, (n2, 1), device=device)
    ranks = torch.rand((n2, ng), device=device).argsort(dim=1).argsort(dim=1)
    gm2 = (ranks < ks).float()
    return torch.cat([gm1, gm2], dim=0) * gav


def _sample_singleton(gav: torch.Tensor, device: torch.device) -> torch.Tensor:
    b, ng = gav.shape
    has_any = gav.max(dim=1).values > 0.5
    sc = torch.rand((b, ng), device=device) * gav - 1e6 * (1.0 - gav)
    return F.one_hot(sc.argmax(dim=1), ng).float() * has_any.float().unsqueeze(1) * gav


def _fit_predictor_core(
    xs_tr: torch.Tensor,
    xc_tr: torch.Tensor,
    md_tr: torch.Tensor,
    y_tr: torch.Tensor,
    xs_va: torch.Tensor,
    xc_va: torch.Tensor,
    md_va: torch.Tensor,
    y_va: torch.Tensor,
    bm: CausalMNARBenchmark,
    seed: int,
    device: torch.device,
    epochs: int = 65,
) -> DualScaleCrossResPredictor:
    torch.manual_seed(seed)
    gav_tr = _avail_groups(md_tr, bm)
    gav_va = _avail_groups(md_va, bm)
    all_groups = ((tuple(range(bm.num_free)),) + bm.groups) if bm.num_free > 0 else bm.groups

    predictor = DualScaleCrossResPredictor(
        num_con=bm.num_total, num_cat=0, most_categories=0, out_dim=2,
        groups=all_groups, hidden_dim=224, num_blocks=3, dropout=0.08, use_cross=True,
    ).to(device)

    val_gen = torch.Generator(device="cpu").manual_seed(seed + 419)
    val_mfs = [_acq_to_feat_mask(torch.zeros_like(gav_va), md_va, bm), _acq_to_feat_mask(gav_va, md_va, bm)]
    for frac in (0.25, 0.55):
        gm = (torch.rand(gav_va.shape, generator=val_gen) < frac).float().to(device) * gav_va
        val_mfs.append(_acq_to_feat_mask(gm, md_va, bm))

    bsz = 256
    opt = torch.optim.AdamW(predictor.parameters(), lr=1.3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    top_ckpts: list[tuple[float, dict[str, torch.Tensor]]] = []
    best_sc, patience = -1e9, 18

    for ep in range(1, epochs + 1):
        predictor.train()
        perm = torch.randperm(len(xs_tr), device=device)
        for s in range(0, len(xs_tr), bsz):
            idx = perm[s:s + bsz]
            if len(idx) < 4:
                continue
            xs, xc, md, y, gav = xs_tr[idx], xc_tr[idx], md_tr[idx], y_tr[idx], gav_tr[idx]
            gm = _sample_masks(gav, bm.max_budget, device)
            mf_sub = _acq_to_feat_mask(gm, md, bm)
            mf_full = _acq_to_feat_mask(gav, md, bm)
            ot = predictor.precompute_obs_tokens(xs, xc)
            lg_s, _ = predictor.forward_from_obs_tokens(ot, mf_sub, calibrated=False)
            lg_f, _ = predictor.forward_from_obs_tokens(ot, mf_full, calibrated=False)
            with torch.no_grad():
                p_f = F.softmax(lg_f, dim=-1)
            loss = (
                F.cross_entropy(lg_s, y)
                + 0.20 * F.cross_entropy(lg_f, y)
                + 0.20 * F.kl_div(F.log_softmax(lg_s, dim=-1), p_f, reduction="batchmean")
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 5.0)
            opt.step()
        sched.step()

        if ep % 2 == 0 or ep == epochs:
            predictor.eval()
            with torch.no_grad():
                sc = float(np.mean([eval_metric(predictor.predict_proba(xs_va, xc_va, vmf), y_va, "auroc") for vmf in val_mfs]))
            snap = {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()}
            top_ckpts.append((sc, snap))
            top_ckpts.sort(key=lambda it: it[0], reverse=True)
            top_ckpts = top_ckpts[:3]
            if sc > best_sc + 1e-5:
                best_sc, patience = sc, 18
            else:
                patience -= 2
                if patience <= 0:
                    break

    avg_st = {
        k: (sum(ck[1][k] for ck in top_ckpts) / float(len(top_ckpts)) if top_ckpts[0][1][k].is_floating_point() else top_ckpts[0][1][k].clone())
        for k in top_ckpts[0][1]
    }
    predictor.load_state_dict(avg_st)
    predictor.eval()
    with torch.no_grad():
        val_lg = torch.cat([predictor.forward_logits(xs_va, xc_va, vm, calibrated=False) for vm in val_mfs[1:]], dim=0)
    predictor.log_temp.fill_(calibrate_temperature_on_val(val_lg, y_va.repeat(len(val_mfs) - 1)))
    return predictor


class SimLIBRAAgent:
    def __init__(self, predictor: DualScaleCrossResPredictor, policy_net: LIBRAPolicyNet, bm: CausalMNARBenchmark):
        self.predictor = predictor.eval()
        self.policy_net = policy_net.eval()
        self.bm = bm
        self.device = next(predictor.parameters()).device

    @torch.no_grad()
    def predict_proba(self, xs: torch.Tensor, xc: torch.Tensor, mf: torch.Tensor) -> torch.Tensor:
        return self.predictor.predict_proba(xs, xc, mf)

    @torch.no_grad()
    def score_groups(
        self,
        xs: torch.Tensor,
        xc: torch.Tensor,
        mf: torch.Tensor,
        mg_acq: torch.Tensor,
        mg_avail: torch.Tensor,
        rem_steps: int = 1,
        chunk_size: int = 2048,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tot = len(xs)
        k_eff = min(max(1, int(rem_steps)), self.bm.max_budget)
        out_s = torch.empty((n_tot, self.bm.num_groups), device=self.device)
        out_b = torch.empty(n_tot, device=self.device)
        for s in range(0, n_tot, chunk_size):
            e = min(s + chunk_size, n_tot)
            raw = self.predictor.encode_raw(xs[s:e], xc[s:e], mf[s:e])
            lg, hf = self.predictor.forward_logits_and_feat(xs[s:e], xc[s:e], mf[s:e], calibrated=True)
            pr = F.softmax(lg, dim=-1)
            u1, qk = self.policy_net(raw, hf, pr, mg_acq[s:e], rem_steps=k_eff)
            el = (1.0 - mg_acq[s:e]) * mg_avail[s:e]
            head = u1 if k_eff == 1 else qk
            sm = torch.where(el > 0.5, head, torch.full_like(head, -1e9))
            out_s[s:e] = sm
            bg = sm.argmax(dim=1, keepdim=True)
            u1_el = torch.where(el > 0.5, u1, torch.full_like(u1, -1e9))
            out_b[s:e] = torch.gather(u1_el, 1, bg).squeeze(1)
        return out_s, out_b


def fit_libra_policy_108(
    predictor: DualScaleCrossResPredictor,
    bm: CausalMNARBenchmark,
    seed: int,
    device: torch.device,
    deconfound: bool = True,
    epochs: int = 36,
) -> SimLIBRAAgent:
    """Fit LIBRA Stage-2 PolicyNet on a frozen observational Stage-1 predictor."""
    torch.manual_seed(seed + (111 if deconfound else 222))
    xs_tr, xc_tr, md_tr, y_tr = bm.X_train_std.to(device), bm.X_train_cdf.to(device), bm.M_train_obs.to(device), bm.y_train.to(device)
    gav_tr = _avail_groups(md_tr, bm)
    xs_va, xc_va, md_va = bm.X_val_std.to(device), bm.X_val_cdf.to(device), bm.M_val_obs.to(device)
    gav_va = _avail_groups(md_va, bm)

    n_tr, n_feat = xs_tr.shape
    ng = bm.num_groups
    costs_t = torch.tensor(bm.costs, dtype=torch.float32, device=device)
    eye_g = torch.eye(ng, device=device)
    g2f = torch.zeros((ng, n_feat), device=device)
    for gi, cols in enumerate(bm.groups):
        g2f[gi, cols] = 1.0
    free_1d = torch.zeros((1, n_feat), device=device)
    if bm.num_free > 0:
        free_1d[0, :bm.num_free] = 1.0

    def gm_to_mf(gm: torch.Tensor, md: torch.Tensor) -> torch.Tensor:
        return (free_1d + (gm @ g2f)).clamp(0.0, 1.0) * md

    with torch.no_grad():
        obs_tok_tr = torch.cat([predictor.precompute_obs_tokens(xs_tr[i:i + 2048], xc_tr[i:i + 2048]) for i in range(0, n_tr, 2048)], dim=0)
        obs_tok_va = torch.cat([predictor.precompute_obs_tokens(xs_va[i:i + 2048], xc_va[i:i + 2048]) for i in range(0, len(xs_va), 2048)], dim=0)
        n_ref = min(n_tr, 4096)
        p_ref = predictor.predict_proba(xs_tr[:n_ref], xc_tr[:n_ref], gm_to_mf(_sample_masks(gav_tr[:n_ref], bm.max_budget, device), md_tr[:n_ref]))
    inf_gen = ExactFunctionalInfluence("auroc", 2, p_ref, y_tr[:n_ref])

    with torch.no_grad():
        n_cal = min(n_tr, 256)
        ot_c, md_c, gav_c = obs_tok_tr[:n_cal], md_tr[:n_cal], gav_tr[:n_cal]
        gm_c = _sample_masks(gav_c, max(1, bm.max_budget - 1), device)
        mf_c = gm_to_mf(gm_c, md_c)
        lg_o, _ = predictor.forward_from_obs_tokens(ot_c, mf_c, calibrated=True)
        po = F.softmax(lg_o, dim=-1)
        gmn = torch.maximum(gm_c.unsqueeze(1), eye_g.unsqueeze(0)) * gav_c.unsqueeze(1)
        mfn = gm_to_mf(gmn.reshape(n_cal * ng, ng), md_c.unsqueeze(1).expand(n_cal, ng, n_feat).reshape(n_cal * ng, n_feat))
        lgn, _ = predictor.forward_from_obs_tokens(
            ot_c.unsqueeze(1).expand(n_cal, ng, n_feat, predictor.tok_dim).reshape(n_cal * ng, n_feat, predictor.tok_dim),
            mfn, calibrated=True,
        )
        pn = F.softmax(lgn, dim=-1).view(n_cal, ng, 2)
        el_c = (1.0 - gm_c) * gav_c
        r1_c = inf_gen.compute(pn, po.unsqueeze(1).expand_as(pn), mode="one_step") / costs_t.unsqueeze(0)
        rt_c = inf_gen.compute(pn, po.unsqueeze(1).expand_as(pn), mode="trajectory") / costs_t.unsqueeze(0)
        cnt_c = el_c.sum().clamp_min(1.0)
        rms_u1 = float(torch.sqrt(((r1_c ** 2) * el_c).sum() / cnt_c).clamp_min(1e-5).item())
        rms_qk = float(torch.sqrt(((rt_c ** 2) * el_c).sum() / cnt_c).clamp_min(1e-5).item())

    policy_net = LIBRAPolicyNet(
        raw_in_dim=predictor.raw_summary_dim, pred_hidden_dim=predictor.hidden_dim,
        out_dim=2, num_groups=ng, max_budget=bm.max_budget, hidden_dim=256,
    ).to(device)
    policy_net.scale_u1.fill_(rms_u1)
    policy_net.scale_qk.fill_(rms_qk)

    target_net = LIBRAPolicyNet(
        raw_in_dim=predictor.raw_summary_dim, pred_hidden_dim=predictor.hidden_dim,
        out_dim=2, num_groups=ng, max_budget=bm.max_budget, hidden_dim=256,
    ).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    bsz = max(32, min(128, 3200 // max(1, ng)))
    steps_per_ep = min(90, max(35, n_tr // bsz))
    opt = torch.optim.AdamW(policy_net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    def compute_batch_loss(xs, xc, ot, md, gav, ep_num: int, train_mode: bool):
        b = len(xs)
        with torch.no_grad():
            n_z = max(2, b // 4)
            n_s = b // 4
            gm_acq = torch.cat([
                torch.zeros((n_z, ng), device=device),
                _sample_singleton(gav[n_z:n_z + n_s], device),
                _sample_masks(gav[n_z + n_s:], max(1, bm.max_budget - 1), device),
            ], dim=0)
            k_rem = torch.cat([
                torch.full((n_z,), bm.max_budget, dtype=torch.long, device=device),
                torch.full((n_s,), max(1, bm.max_budget - 1), dtype=torch.long, device=device),
                (bm.max_budget - gm_acq[n_z + n_s:].sum(dim=1).long()).clamp(1, bm.max_budget),
            ], dim=0)
            force_k1 = torch.rand(b, device=device) < 0.25
            k_rem = torch.where(force_k1, torch.ones_like(k_rem), k_rem)

            mf_cur = gm_to_mf(gm_acq, md)
            raw_cur = predictor.encode_raw(xs, xc, mf_cur)
            lg_cur, hf_cur = predictor.forward_from_obs_tokens(ot, mf_cur, calibrated=True)
            p_cur = F.softmax(lg_cur, dim=-1)

            gm_next = torch.maximum(gm_acq.unsqueeze(1), eye_g.unsqueeze(0)) * gav.unsqueeze(1)
            mf_next = gm_to_mf(gm_next.reshape(b * ng, ng), md.unsqueeze(1).expand(b, ng, n_feat).reshape(b * ng, n_feat))
            ot_rep = ot.unsqueeze(1).expand(b, ng, n_feat, predictor.tok_dim).reshape(b * ng, n_feat, predictor.tok_dim)
            lg_next, hf_next = predictor.forward_from_obs_tokens(ot_rep, mf_next, calibrated=True)
            p_next = F.softmax(lg_next, dim=-1).view(b, ng, 2)

            xs_rep = xs.unsqueeze(1).expand(b, ng, n_feat).reshape(b * ng, n_feat)
            xc_rep = xc.unsqueeze(1).expand(b, ng, n_feat).reshape(b * ng, n_feat)
            raw_next = predictor.encode_raw(xs_rep, xc_rep, mf_next)
            k_next = (k_rem - 1).clamp_min(1).unsqueeze(1).expand(b, ng).reshape(b * ng)
            _, qk_tn = target_net(
                raw_next, hf_next, p_next.reshape(b * ng, 2), gm_next.reshape(b * ng, ng), rem_steps=k_next
            )
            q_next_raw = qk_tn.view(b, ng, ng)
            el_next = (1.0 - gm_next) * gav.unsqueeze(1)
            he_next = el_next.max(dim=-1).values > 0.5
            max_qn = torch.where(
                he_next,
                torch.where(el_next > 0.5, q_next_raw, torch.full_like(q_next_raw, -1e9)).max(dim=-1).values,
                torch.zeros((b, ng), device=device),
            )

        elig_cur = (1.0 - gm_acq) * gav
        denom = elig_cur.sum().clamp_min(1.0)
        pred_u1, pred_qk, log_pbar = policy_net.forward_with_pbar(raw_cur, hf_cur, p_cur, gm_acq, rem_steps=k_rem)
        l_pbar = (-(p_next.detach() * log_pbar).sum(dim=-1) * elig_cur).sum() / denom

        with torch.no_grad():
            if deconfound and ep_num >= 4:
                _, _, log_pb_ref = target_net.forward_with_pbar(raw_cur, hf_cur, p_cur, gm_acq, rem_steps=k_rem)
                p_base = log_pb_ref.exp()
            else:
                p_base = p_cur.unsqueeze(1).expand_as(p_next)

            r_1step = (inf_gen.compute(p_next, p_base, mode="one_step") / costs_t.unsqueeze(0)) * gav
            r_traj = (inf_gen.compute(p_next, p_base, mode="trajectory") / costs_t.unsqueeze(0)) * gav
            kf = k_rem.float().unsqueeze(1)
            y_qk = torch.where(
                (k_rem == 1).view(b, 1),
                0.5 * r_traj,
                ((kf - 0.5) / kf) * r_traj + ((kf - 1.0) / kf) * (max_qn * gav),
            )

        unacq = 1.0 - gm_acq
        denom_u = unacq.sum().clamp_min(1.0)
        l_u1 = ((((pred_u1 - r_1step) / rms_u1) ** 2) * unacq).sum() / denom_u
        l_qk = ((((pred_qk - y_qk) / rms_qk) ** 2) * unacq).sum() / denom_u
        loss = l_u1 + l_qk + 0.75 * l_pbar
        if not train_mode:
            return float((l_u1 + l_qk + 0.5 * l_pbar).item())
        return loss

    best_val_loss = 1e9
    best_st = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}
    val_bsz = min(len(xs_va), 256)
    warmup_ep = min(10, max(5, epochs // 3))

    for ep in range(1, epochs + 1):
        policy_net.train()
        for _ in range(steps_per_ep):
            idx = torch.randint(0, n_tr, (bsz,), device=device)
            loss_q = compute_batch_loss(xs_tr[idx], xc_tr[idx], obs_tok_tr[idx], md_tr[idx], gav_tr[idx], ep, train_mode=True)
            opt.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 5.0)
            opt.step()
            with torch.no_grad():
                for pt, pp in zip(target_net.parameters(), policy_net.parameters()):
                    pt.data.mul_(0.90).add_(pp.data, alpha=0.10)
        sched.step()

        if ep >= warmup_ep and (ep % 2 == 0 or ep == epochs):
            policy_net.eval()
            with torch.no_grad():
                v_loss = compute_batch_loss(
                    xs_va[:val_bsz], xc_va[:val_bsz], obs_tok_va[:val_bsz], md_va[:val_bsz], gav_va[:val_bsz], ep, train_mode=False
                )
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_st = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}

    policy_net.load_state_dict(best_st)
    policy_net.eval()
    return SimLIBRAAgent(predictor, policy_net, bm)


@torch.no_grad()
def evaluate_causal_mnar_worlds(
    agent: SimLIBRAAgent,
    clean_ref: DualScaleCrossResPredictor,
    bm: CausalMNARBenchmark,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate agent under BOTH World A (observational log) and World B (do-acquire + clean_ref)."""
    xs_o, xc_o, md_o = bm.X_test_obs_std.to(device), bm.X_test_obs_cdf.to(device), bm.M_test_obs.to(device)
    gav_o = _avail_groups(md_o, bm)
    xs_t, xc_t = bm.X_test_true_std.to(device), bm.X_test_true_cdf.to(device)
    xs_c, xc_c = bm.X_clean_test_std.to(device), bm.X_clean_test_cdf.to(device)
    md_do = bm.M_test_do.to(device)
    gav_do = _avail_groups(md_do, bm)
    y_np = bm.y_test.cpu().numpy()

    ng = bm.num_groups
    diag_set = set(bm.true_diag_groups)
    spur_set = set(bm.spurious_groups)

    def rollout_world(xs, xc, md, gav, eval_clean: bool):
        gm = torch.zeros((len(xs), ng), device=device)
        mf = _acq_to_feat_mask(gm, md, bm)

        def eval_probs(m_feat):
            if eval_clean:
                return clean_ref.predict_proba(xs_c, xc_c, m_feat)[:, 1].cpu().numpy()
            return agent.predict_proba(xs, xc, m_feat)[:, 1].cpu().numpy()

        auroc_curve = [float(roc_auc_score(y_np, eval_probs(mf)))]
        picks_list = []
        for st in range(bm.max_budget):
            sc, _ = agent.score_groups(xs, xc, mf, gm, gav, rem_steps=bm.max_budget - st)
            el = (1.0 - gm) * gav
            he = el.max(dim=1, keepdim=True).values > 0.5
            sf = torch.where(he, sc, (1.0 - gm) * 1e-3 - gm * 1e9)
            pk = sf.argmax(dim=1)
            picks_list.append(pk.cpu().numpy())
            gm.scatter_(1, pk.unsqueeze(1), 1.0)
            mf = _acq_to_feat_mask(gm, md, bm)
            auroc_curve.append(float(roc_auc_score(y_np, eval_probs(mf))))

        picks_arr = np.stack(picks_list, axis=1)
        seq_auc = float(sk_auc(np.arange(bm.max_budget + 1), np.asarray(auroc_curve)) / max(1, bm.max_budget))
        return {
            "b0": auroc_curve[0],
            "final": auroc_curve[-1],
            "seq_auc": seq_auc,
            "diag_k1_pct": float(100.0 * np.mean(np.isin(picks_arr[:, 0], list(diag_set)))),
            "spur_k1_pct": float(100.0 * np.mean(np.isin(picks_arr[:, 0], list(spur_set)))),
            "spur_all_pct": float(100.0 * np.mean(np.isin(picks_arr, list(spur_set)))),
        }

    wa = rollout_world(xs_o, xc_o, md_o, gav_o, eval_clean=False)
    wb = rollout_world(xs_t, xc_t, md_do, gav_do, eval_clean=True)
    return {
        "world_a_seq_auc": wa["seq_auc"],
        "world_b_seq_auc": wb["seq_auc"],
        "world_a_final": wa["final"],
        "world_b_b0": wb["b0"],
        "world_b_final": wb["final"],
        "world_b_gain": wb["final"] - wb["b0"],
        "diag_step1_rate": wb["diag_k1_pct"] / 100.0,
        "decoy_step1_rate": wb["spur_k1_pct"] / 100.0,
        "decoy_all_steps_rate": wb["spur_all_pct"] / 100.0,
    }


def run_mnar_comparison(
    alphas: tuple[float, ...] = (0.0, 3.0),
    seeds: tuple[int, ...] = (0,),
    device: torch.device | None = None,
    epochs_pred: int = 35,
    epochs_policy: int = 22,
) -> list[dict]:
    """Run controlled World-A vs World-B comparison on identical frozen Stage-1 predictor."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for alpha in alphas:
        for seed in seeds:
            bm = make_synthetic_mnar_ehr(alpha=alpha, seed=seed)
            obs_pred = _fit_predictor_core(
                bm.X_train_std.to(dev), bm.X_train_cdf.to(dev), bm.M_train_obs.to(dev), bm.y_train.to(dev),
                bm.X_val_std.to(dev), bm.X_val_cdf.to(dev), bm.M_val_obs.to(dev), bm.y_val.to(dev),
                bm, seed=seed, device=dev, epochs=epochs_pred,
            )
            clean_ref = _fit_predictor_core(
                bm.X_clean_train_std.to(dev), bm.X_clean_train_cdf.to(dev), bm.M_clean_train.to(dev), bm.y_train.to(dev),
                bm.X_clean_val_std.to(dev), bm.X_clean_val_cdf.to(dev), bm.M_clean_val.to(dev), bm.y_val.to(dev),
                bm, seed=seed + 999, device=dev, epochs=epochs_pred,
            )
            for deconf in (False, True):
                agent = fit_libra_policy_108(obs_pred, bm, seed=seed, device=dev, deconfound=deconf, epochs=epochs_policy)
                metrics = evaluate_causal_mnar_worlds(agent, clean_ref, bm, dev)
                results.append({
                    "alpha": alpha,
                    "seed": seed,
                    "method": "LIBRA_Deconfounded" if deconf else "LIBRA_NoDeconfound",
                    **metrics,
                })
    return results
