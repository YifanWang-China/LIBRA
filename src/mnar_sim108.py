"""Controlled Causal MNAR Intervention Benchmark (Experiment 108 — Proving Theorem 1B).

Two complementary controlled causal validation suites:
  1. Benchmark A (`Synthetic Causal MNAR EHR`, confounding strength alpha in {0, 1, 2, 3}):
     - Free baseline X_0 in R^4, G=8 candidate diagnostic panels:
         Panels 0..1: True diagnostic (causal on Y; ~65% observational availability, near-independent of Z).
         Panels 2..3: Spurious confounded noise (X_g _|_ Y | Z, but P(M_g=1 | Z) = sigmoid(alpha*Z - 0.2)).
         Panels 4..7: Pure MCAR noise (P(M_g=1) = 0.65).
     - Compares observational retrospective replay (World A) vs prospective interventional deployment
       do(acquire g) (World B, evaluated by an independent clean complete-data reference predictor).

  2. Benchmark B (`PhysioNet Semi-Synthetic MNAR Stress Test`, blind seeds 5..9):
     - Official PhysioNet ICU cohort augmented with 2 independent N(0, 1) noise features whose
       historical availability masks strongly leak Y (P(M=1|Y=1)=0.85, P(M=1|Y=0)=0.15).
     - Evaluates prospective do(acquire) AUROC / Q50 and Spurious Noise Acquisition Rate (%).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import auc as sk_auc, average_precision_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP100_DIR = ROOT / "experiments" / "100_scope_public_benchmarks"
EXP105_DIR = ROOT / "experiments" / "105_libra_public_blind_benchmarks"
SEFA_REPO = ROOT.parent / "cost_aware_reference_code" / "sefa_3af8da2c"

for _p in (str(EXP100_DIR), str(EXP105_DIR), str(SEFA_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines100 import OfficialBaselinePolicy, SamePredictorCounterfactualPolicy  # noqa: E402
from datasets100 import BenchmarkSplit, _fit_transforms, load_benchmark  # noqa: E402
from eval100 import eval_metric  # noqa: E402
from libra105 import (  # noqa: E402
    DualScaleCrossResPredictor,
    ExactFunctionalInfluence,
    LIBRAPolicyNet,
    calibrate_temperature_on_val,
    groups_to_feat_mask,
)
try:
    from models.constants import log_eps  # noqa: E402
    from models.dime import DIME  # noqa: E402
    from models.fixed_mlp import FixedMLP  # noqa: E402
    from models.gdfs import GDFS  # noqa: E402
    from models.sefa import SEFA  # noqa: E402
except ImportError:
    log_eps = 1e-8
    DIME = FixedMLP = GDFS = SEFA = None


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
    # Observational training & validation (what models actually see!)
    X_train_std: torch.Tensor
    X_val_std: torch.Tensor
    X_train_cdf: torch.Tensor
    X_val_cdf: torch.Tensor
    M_train_obs: torch.Tensor
    M_val_obs: torch.Tensor
    y_train: torch.Tensor
    y_val: torch.Tensor
    # Test set (withheld when allow_test=False)
    X_test_obs_std: torch.Tensor | None
    X_test_obs_cdf: torch.Tensor | None
    M_test_obs: torch.Tensor | None
    X_test_true_std: torch.Tensor | None
    X_test_true_cdf: torch.Tensor | None
    M_test_do: torch.Tensor | None
    y_test: torch.Tensor | None
    # Clean MCAR / Complete training split (used ONLY to train the independent World-B referee!)
    X_clean_train_std: torch.Tensor
    X_clean_val_std: torch.Tensor
    X_clean_test_std: torch.Tensor | None
    X_clean_train_cdf: torch.Tensor
    X_clean_val_cdf: torch.Tensor
    X_clean_test_cdf: torch.Tensor | None
    M_clean_train: torch.Tensor
    M_clean_val: torch.Tensor


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def make_synthetic_mnar_ehr(
    alpha: float,
    seed: int,
    allow_test: bool = False,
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

    # Outcome depends causally on X_free[:, 0..1], true diagnostic panels 0..1 (cols 4..5), and latent Z
    logit_y = (
        0.5 * x_free[:, 0]
        - 0.5 * x_free[:, 1]
        + 1.6 * x_panels[:, 0]
        - 1.5 * x_panels[:, 1]
        + 1.8 * z
    )
    y_np = rng.binomial(1, _sigmoid(logit_y)).astype(np.int64)

    # Observational missingness mask
    m_obs = np.ones((n_tot, 12), dtype=np.float32)
    # Panels 0, 1 (cols 4, 5): weakly related to Z, ~65% observed
    for col in (4, 5):
        m_obs[:, col] = rng.binomial(1, _sigmoid(0.6 + 0.1 * z)).astype(np.float32)
    # Panels 2, 3 (cols 6, 7): PURE NOISE values, strongly confounded ordering P(M=1|Z) = sig(alpha*Z - 0.2)
    for col in (6, 7):
        m_obs[:, col] = rng.binomial(1, _sigmoid(alpha * z - 0.2)).astype(np.float32)
    # Panels 4..7 (cols 8..11): MCAR pure noise, P(M=1) = 0.65
    for col in (8, 9, 10, 11):
        m_obs[:, col] = rng.binomial(1, 0.65, size=n_tot).astype(np.float32)

    X_true = torch.from_numpy(x_full)
    M_obs = torch.from_numpy(m_obs)
    X_obs = X_true * M_obs
    Y = torch.from_numpy(y_np)

    tr = slice(0, n_train)
    va = slice(n_train, n_train + n_val)
    te = slice(n_train + n_val, n_tot)

    # Observational transforms fit strictly on (X_train, M_train_obs)
    s_tr, s_va, s_te_obs, c_tr, c_va, c_te_obs = _fit_transforms(
        X_obs[tr], X_obs[va], X_obs[te],
        M_obs[tr], M_obs[va], M_obs[te],
        num_con=12, num_cat=0, seed=5000 + seed,
        size_normal=1e-5, ratio_uniform=0.05,
    )
    # In World B (do-acquire), any panel can be physically measured -> apply the SAME obs train scaler
    # to the complete X_test_true under M_do = 1 (so interventional values are on the identical train scale!)
    M_do_all = torch.ones_like(X_true)
    _, _, s_te_true, _, _, c_te_true = _fit_transforms(
        X_obs[tr], X_obs[va], X_true[te],
        M_obs[tr], M_obs[va], M_do_all[te],
        num_con=12, num_cat=0, seed=5000 + seed,
        size_normal=1e-5, ratio_uniform=0.05,
    )

    # Clean complete-data transforms for independent World-B referee predictor
    sc_tr, sc_va, sc_te, cc_tr, cc_va, cc_te = _fit_transforms(
        X_true[tr], X_true[va], X_true[te],
        M_do_all[tr], M_do_all[va], M_do_all[te],
        num_con=12, num_cat=0, seed=5000 + seed,
        size_normal=1e-5, ratio_uniform=0.05,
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
        X_test_obs_std=s_te_obs if allow_test else None,
        X_test_obs_cdf=c_te_obs if allow_test else None,
        M_test_obs=M_obs[te] if allow_test else None,
        X_test_true_std=s_te_true if allow_test else None,
        X_test_true_cdf=c_te_true if allow_test else None,
        M_test_do=M_do_all[te] if allow_test else None,
        y_test=Y[te] if allow_test else None,
        X_clean_train_std=sc_tr,
        X_clean_val_std=sc_va,
        X_clean_test_std=sc_te if allow_test else None,
        X_clean_train_cdf=cc_tr,
        X_clean_val_cdf=cc_va,
        X_clean_test_cdf=cc_te if allow_test else None,
        M_clean_train=M_do_all[tr],
        M_clean_val=M_do_all[va],
    )


def make_physionet_semisynth_mnar(seed: int, allow_test: bool = False) -> CausalMNARBenchmark:
    """Official PhysioNet ICU cohort augmented with 2 pure N(0,1) noise features whose
    historical availability masks strongly leak Y: P(M=1|Y=1)=0.85, P(M=1|Y=0)=0.15.
    """
    sp = load_benchmark("physionet", split_seed=seed, allow_test=True)
    d0 = sp.num_con
    rng = np.random.default_rng(208000 + 131 * seed)

    def augment_split(xs: torch.Tensor, xc: torch.Tensor, md: torch.Tensor, y: torch.Tensor, is_clean: bool = False):
        n = len(xs)
        z_noise = torch.from_numpy(rng.normal(size=(n, 2)).astype(np.float32))
        z_cdf = torch.distributions.Normal(0.0, 1.0).cdf(z_noise)
        if is_clean:
            # Independent MCAR 50% availability on the 2 noise columns for clean World-B referee
            m_sp = torch.from_numpy(rng.binomial(1, 0.5, size=(n, 2)).astype(np.float32))
        else:
            p_m = np.where(y.numpy() == 1, 0.85, 0.15)
            m_sp = torch.stack([
                torch.from_numpy(rng.binomial(1, p_m).astype(np.float32)),
                torch.from_numpy(rng.binomial(1, p_m).astype(np.float32)),
            ], dim=1)
        return (
            torch.cat([xs, z_noise * m_sp], dim=1),
            torch.cat([xc, z_cdf * m_sp], dim=1),
            torch.cat([md, m_sp], dim=1),
            z_noise,
            z_cdf,
        )

    xs_tr, xc_tr, md_tr, _, _ = augment_split(sp.X_train_std, sp.X_train_cdf, sp.M_train, sp.y_train, is_clean=False)
    xs_va, xc_va, md_va, _, _ = augment_split(sp.X_val_std, sp.X_val_cdf, sp.M_val, sp.y_val, is_clean=False)
    xs_te_o, xc_te_o, md_te_o, zn_te, zc_te = augment_split(sp.X_test_std, sp.X_test_cdf, sp.M_test, sp.y_test, is_clean=False)

    # In World B (do-acquire), real PhysioNet columns still only have values where sp.M_test == 1,
    # while ordering the 2 newly deployable (spurious noise) tests reveals their true N(0,1) noise values!
    xs_te_t = torch.cat([sp.X_test_std, zn_te], dim=1)
    xc_te_t = torch.cat([sp.X_test_cdf, zc_te], dim=1)
    md_te_do = torch.cat([sp.M_test, torch.ones((len(zn_te), 2), dtype=torch.float32)], dim=1)

    # Clean referee training split (official PhysioNet + MCAR noise on cols d0..d0+1)
    xsc_tr, xcc_tr, mdc_tr, _, _ = augment_split(sp.X_train_std, sp.X_train_cdf, sp.M_train, sp.y_train, is_clean=True)
    xsc_va, xcc_va, mdc_va, _, _ = augment_split(sp.X_val_std, sp.X_val_cdf, sp.M_val, sp.y_val, is_clean=True)

    n_tot = d0 + 2
    groups = tuple((j,) for j in range(n_tot))
    return CausalMNARBenchmark(
        name="physionet_semisynth_mnar",
        alpha=3.47,  # log(0.85/0.15) - log(0.15/0.85) = 2 * log(5.67) = 3.47 log-odds gap
        seed=seed,
        metric="auroc",
        num_free=0,
        num_total=n_tot,
        num_groups=n_tot,
        groups=groups,
        costs=np.ones(n_tot, dtype=np.float32),
        max_budget=sp.max_budget,
        true_diag_groups=tuple(range(d0)),
        spurious_groups=(d0, d0 + 1),
        X_train_std=xs_tr,
        X_val_std=xs_va,
        X_train_cdf=xc_tr,
        X_val_cdf=xc_va,
        M_train_obs=md_tr,
        M_val_obs=md_va,
        y_train=sp.y_train,
        y_val=sp.y_val,
        X_test_obs_std=xs_te_o if allow_test else None,
        X_test_obs_cdf=xc_te_o if allow_test else None,
        M_test_obs=md_te_o if allow_test else None,
        X_test_true_std=xs_te_t if allow_test else None,
        X_test_true_cdf=xc_te_t if allow_test else None,
        M_test_do=md_te_do if allow_test else None,
        y_test=sp.y_test if allow_test else None,
        X_clean_train_std=xsc_tr,
        X_clean_val_std=xsc_va,
        X_clean_test_std=xs_te_t if allow_test else None,
        X_clean_train_cdf=xcc_tr,
        X_clean_val_cdf=xcc_va,
        X_clean_test_cdf=xc_te_t if allow_test else None,
        M_clean_train=mdc_tr,
        M_clean_val=mdc_va,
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
) -> DualScaleCrossResPredictor:
    torch.manual_seed(seed)
    gav_tr = _avail_groups(md_tr, bm)
    gav_va = _avail_groups(md_va, bm)
    all_groups = ((tuple(range(bm.num_free)),) + bm.groups) if bm.num_free > 0 else bm.groups

    predictor = DualScaleCrossResPredictor(
        num_con=bm.num_total,
        num_cat=0,
        most_categories=0,
        out_dim=2,
        groups=all_groups,
        hidden_dim=224,
        num_blocks=3,
        dropout=0.08,
        use_cross=True,
    ).to(device)

    val_gen = torch.Generator(device="cpu").manual_seed(seed + 419)
    val_mfs = [_acq_to_feat_mask(torch.zeros_like(gav_va), md_va, bm), _acq_to_feat_mask(gav_va, md_va, bm)]
    for frac in (0.25, 0.55):
        gm = (torch.rand(gav_va.shape, generator=val_gen) < frac).float().to(device) * gav_va
        val_mfs.append(_acq_to_feat_mask(gm, md_va, bm))

    epochs = 65
    bsz = 256
    opt = torch.optim.AdamW(predictor.parameters(), lr=1.3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    top_ckpts: list[tuple[float, dict[str, torch.Tensor]]] = []
    best_sc = -1e9
    patience = 18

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
                best_sc = sc
                patience = 18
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
) -> SimLIBRAAgent:
    """Fit LIBRA Stage-2 PolicyNet on frozen observational predictor with EXACT k_rem==2 scale alignment."""
    torch.manual_seed(seed + (111 if deconfound else 222))
    xs_tr = bm.X_train_std.to(device)
    xc_tr = bm.X_train_cdf.to(device)
    md_tr = bm.M_train_obs.to(device)
    y_tr = bm.y_train.to(device)
    gav_tr = _avail_groups(md_tr, bm)

    xs_va = bm.X_val_std.to(device)
    xc_va = bm.X_val_cdf.to(device)
    md_va = bm.M_val_obs.to(device)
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
        raw_in_dim=predictor.raw_summary_dim,
        pred_hidden_dim=predictor.hidden_dim,
        out_dim=2,
        num_groups=ng,
        max_budget=bm.max_budget,
        hidden_dim=256,
    ).to(device)
    policy_net.scale_u1.fill_(rms_u1)
    policy_net.scale_qk.fill_(rms_qk)

    target_net = LIBRAPolicyNet(
        raw_in_dim=predictor.raw_summary_dim,
        pred_hidden_dim=predictor.hidden_dim,
        out_dim=2,
        num_groups=ng,
        max_budget=bm.max_budget,
        hidden_dim=256,
    ).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    bsz = max(32, min(128, 3200 // max(1, ng)))
    epochs = 36
    steps_per_ep = min(90, max(35, n_tr // bsz))
    opt = torch.optim.AdamW(policy_net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    def compute_batch_loss(xs, xc, ot, md, gav, ep_num: int, train_mode: bool):
        b = len(xs)
        with torch.no_grad():
            n_z = max(2, b // 4)
            n_s = b // 4
            n_r = b - n_z - n_s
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
            force_k1 = (torch.rand(b, device=device) < 0.25)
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
            # Fixed k_rem == 2 scale alignment: always bootstrap directly from target_net qk!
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

        # Select converged policy checkpoint after head_pbar warmup using held-out val deconfounded Bellman loss!
        if ep >= 10 and (ep % 2 == 0 or ep == epochs):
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


def _sample_singleton(gav: torch.Tensor, device: torch.device) -> torch.Tensor:
    b, ng = gav.shape
    has_any = gav.max(dim=1).values > 0.5
    sc = torch.rand((b, ng), device=device) * gav - 1e6 * (1.0 - gav)
    return F.one_hot(sc.argmax(dim=1), ng).float() * has_any.float().unsqueeze(1) * gav


def fit_baselines_108(bm: CausalMNARBenchmark, seed: int, device: torch.device) -> dict:
    """Fit matched-capacity observational baselines (FixedMLP, SEFA, DIME, GDFS, AACO_kNN) with free features preserved."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    xs_tr, xc_tr, md_tr, y_tr = bm.X_train_std.to(device), bm.X_train_cdf.to(device), bm.M_train_obs.to(device), bm.y_train.to(device)
    xs_va, xc_va, md_va, y_va = bm.X_val_std.to(device), bm.X_val_cdf.to(device), bm.M_val_obs.to(device), bm.y_val
    gav_tr = _avail_groups(md_tr, bm)
    gav_va = _avail_groups(md_va, bm)
    n_tr, n_feat = xs_tr.shape
    ng = bm.num_groups
    bsz = 256
    mf_va_0 = _acq_to_feat_mask(torch.zeros_like(gav_va), md_va, bm)
    mf_va_f = _acq_to_feat_mask(gav_va, md_va, bm)

    base_cfg = {
        "dataset": bm.name, "num_con_features": n_feat, "num_cat_features": 0,
        "most_categories": 0, "out_dim": 2, "metric": "auroc", "max_dim": bm.max_budget, "batchsize": bsz,
    }

    # 1. FixedMLP + greedy static ordering on X_train
    fixed_m = FixedMLP({**base_cfg, "hidden_dim": 224, "num_hidden": 3, "epochs": 40, "lr": 1e-3, "patience": 5}).to(device)
    opt = Adam(fixed_m.parameters(), lr=1e-3, weight_decay=1e-4)
    best_sc, best_st = -1e9, None
    for _ in range(36):
        fixed_m.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz):
            idx = perm[s:s + bsz]
            if len(idx) < 4:
                continue
            gm = _sample_masks(gav_tr[idx], bm.max_budget, device)
            mf = _acq_to_feat_mask(gm, md_tr[idx], bm)
            mff = _acq_to_feat_mask(gav_tr[idx], md_tr[idx], bm)
            loss = fixed_m.loss_func(xs_tr[idx], y_tr[idx], mf, mff)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        fixed_m.eval()
        with torch.no_grad():
            sc = 0.5 * (
                eval_metric(fixed_m.predict(xs_va, mf_va_0), y_va, "auroc")
                + eval_metric(fixed_m.predict(xs_va, mf_va_f), y_va, "auroc")
            )
        if sc > best_sc:
            best_sc = sc
            best_st = {k: v.detach().cpu().clone() for k, v in fixed_m.state_dict().items()}
    fixed_m.load_state_dict(best_st)
    fixed_m.eval()

    # Greedy sequential static order on train subset
    n_sub = min(n_tr, 4000)
    chosen: list[int] = []
    rem = list(range(ng))
    with torch.no_grad():
        for _ in range(min(ng, bm.max_budget + 2)):
            if len(rem) <= 1:
                break
            best_g, best_m = rem[0], -1e9
            for g in rem:
                gm = torch.zeros((n_sub, ng), device=device)
                gm[:, chosen + [g]] = 1.0
                mf = _acq_to_feat_mask(gm, md_tr[:n_sub], bm)
                sc = eval_metric(fixed_m.predict(xs_tr[:n_sub], mf), bm.y_train[:n_sub], "auroc")
                if sc > best_m:
                    best_m, best_g = sc, g
            chosen.append(best_g)
            rem.remove(best_g)
    chosen.extend(rem)
    fixed_scores = torch.zeros(ng, device=device)
    for rk, gi in enumerate(chosen):
        fixed_scores[gi] = float(ng - rk)

    # 2. SEFA
    cfg_s = {
        **base_cfg, "latent_dim": 6, "num_hidden_predictor": 3, "hidden_dim_predictor": 192,
        "num_hidden_encoder": 2, "hidden_dim_encoder": 32, "num_samples_train": 64,
        "num_samples_predict": 128, "num_samples_acquire": 128, "beta": 0.0005,
    }
    sefa_m = SEFA(cfg_s).to(device)
    opt = Adam(sefa_m.parameters(), lr=1e-3, weight_decay=1e-4)
    best_sc, best_st = -1e9, None
    for _ in range(36):
        sefa_m.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz):
            idx = perm[s:s + bsz]
            if len(idx) < 4:
                continue
            gm = _sample_masks(gav_tr[idx], bm.max_budget, device)
            mf = _acq_to_feat_mask(gm, md_tr[idx], bm)
            mff = _acq_to_feat_mask(gav_tr[idx], md_tr[idx], bm)
            loss = sefa_m.loss_func(xc_tr[idx], y_tr[idx], mf, mff)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sefa_m.eval()
        with torch.no_grad():
            sc = 0.5 * (
                eval_metric(sefa_m.predict(xc_va, mf_va_0), y_va, "auroc")
                + eval_metric(sefa_m.predict(xc_va, mf_va_f), y_va, "auroc")
            )
        if sc > best_sc:
            best_sc = sc
            best_st = {k: v.detach().cpu().clone() for k, v in sefa_m.state_dict().items()}
    sefa_m.load_state_dict(best_st)
    sefa_m.eval()

    # 3. DIME
    cfg_d = {
        **base_cfg, "hidden_dim": 224, "num_hidden": 3, "share_parameters": False,
        "pretrain_epochs": 30, "pretrain_lr": 1e-3, "epochs": 8, "lr": 3e-4, "patience": 4, "eps_initial": 0.35,
    }
    dime_m = DIME(cfg_d).to(device)
    opt = Adam(dime_m.parameters(), lr=1e-3, weight_decay=1e-4)
    best_sc, best_st = -1e9, None
    for _ in range(28):
        dime_m.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz):
            idx = perm[s:s + bsz]
            if len(idx) < 4:
                continue
            mf = _acq_to_feat_mask(_sample_masks(gav_tr[idx], bm.max_budget, device), md_tr[idx], bm)
            loss = F.cross_entropy(dime_m.predictor(xs_tr[idx], mf), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        dime_m.eval()
        with torch.no_grad():
            sc = 0.5 * (eval_metric(dime_m.predict(xs_va, mf_va_0), y_va, "auroc") + eval_metric(dime_m.predict(xs_va, mf_va_f), y_va, "auroc"))
        if sc > best_sc:
            best_sc = sc
            best_st = {k: v.detach().cpu().clone() for k, v in dime_m.state_dict().items()}
    dime_m.load_state_dict(best_st)
    best_d_st = {k: v.detach().cpu().clone() for k, v in dime_m.state_dict().items()}
    best_d_val = -1e9
    opt_d = Adam(dime_m.parameters(), lr=3e-4, weight_decay=1e-4)
    for eps in np.linspace(0.35, 0.05, 8):
        dime_m.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz):
            idx = perm[s:s + bsz]
            if len(idx) < 4:
                continue
            x, md, y, gav = xs_tr[idx], md_tr[idx], y_tr[idx], gav_tr[idx]
            opt_d.zero_grad(set_to_none=True)
            gm_acq = torch.zeros((len(x), ng), device=device)
            mf_acq = _acq_to_feat_mask(gm_acq, md, bm)
            p_prev = dime_m.predictor(x, mf_acq)
            l_prev = F.cross_entropy(p_prev, y, reduction="none")
            (l_prev.mean() / (bm.max_budget + 1)).backward()
            l_prev = l_prev.detach()
            for _ in range(bm.max_budget):
                pr_p = F.softmax(p_prev, dim=-1).detach()
                hp = -torch.sum(pr_p * torch.log(pr_p + log_eps), dim=-1, keepdim=True).detach()
                cmi_f = hp * dime_m.value(x, mf_acq)
                cmi_g = torch.stack([cmi_f[:, cols].mean(dim=1) for cols in bm.groups], dim=1)
                el = (1.0 - gm_acq) * gav
                c_max = F.one_hot((cmi_g * el + (1.0 - gm_acq) * 1e-6).argmax(dim=-1), ng).float()
                unif = F.one_hot((torch.rand_like(cmi_g) * el + (1.0 - gm_acq) * 1e-6).argmax(dim=-1), ng).float()
                ch_g = torch.bernoulli(torch.full((len(x), 1), float(1.0 - eps), device=device))
                g_up = (ch_g * c_max + (1.0 - ch_g) * unif) * el
                gm_acq = torch.max(gm_acq, g_up)
                mf_acq = _acq_to_feat_mask(gm_acq, md, bm)
                p_nxt = dime_m.predictor(x, mf_acq)
                l_nxt = F.cross_entropy(p_nxt, y, reduction="none")
                (l_nxt.mean() / (bm.max_budget + 1)).backward()
                delta = (l_prev - l_nxt).detach()
                (((cmi_g * g_up).sum(dim=-1) - delta) ** 2).mean().backward()
                l_prev = l_nxt.detach()
                p_prev = p_nxt
            opt_d.step()
        dime_m.eval()
        with torch.no_grad():
            va_sc = _eval_val_obs_auc(dime_m, None, xs_va, xc_va, md_va, y_va, bm, "dime")
        if va_sc > best_d_val:
            best_d_val = va_sc
            best_d_st = {k: v.detach().cpu().clone() for k, v in dime_m.state_dict().items()}
    dime_m.load_state_dict(best_d_st)
    dime_m.eval()

    # 4. GDFS
    from torch.distributions import RelaxedOneHotCategorical

    gdfs_m = GDFS({**base_cfg, "hidden_dim": 224, "num_hidden": 3, "share_parameters": False, "pretrain_epochs": 28, "pretrain_lr": 1e-3, "epochs": 8, "lr": 3e-4, "patience": 4, "temp_initial": 0.5}).to(device)
    opt = Adam(gdfs_m.parameters(), lr=1e-3, weight_decay=1e-4)
    best_sc, best_st = -1e9, None
    for _ in range(28):
        gdfs_m.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz):
            idx = perm[s:s + bsz]
            if len(idx) < 4:
                continue
            mf = _acq_to_feat_mask(_sample_masks(gav_tr[idx], bm.max_budget, device), md_tr[idx], bm)
            loss = F.cross_entropy(gdfs_m.predictor(xs_tr[idx], mf), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        gdfs_m.eval()
        with torch.no_grad():
            sc = 0.5 * (eval_metric(gdfs_m.predict(xs_va, mf_va_0), y_va, "auroc") + eval_metric(gdfs_m.predict(xs_va, mf_va_f), y_va, "auroc"))
        if sc > best_sc:
            best_sc = sc
            best_st = {k: v.detach().cpu().clone() for k, v in gdfs_m.state_dict().items()}
    gdfs_m.load_state_dict(best_st)
    best_g_st = {k: v.detach().cpu().clone() for k, v in gdfs_m.state_dict().items()}
    best_g_val = -1e9
    opt_g = Adam(gdfs_m.parameters(), lr=3e-4, weight_decay=1e-4)
    for temp in np.geomspace(0.8, 0.2, 8):
        gdfs_m.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz):
            idx = perm[s:s + bsz]
            if len(idx) < 4:
                continue
            x, md, y, gav = xs_tr[idx], md_tr[idx], y_tr[idx], gav_tr[idx]
            opt_g.zero_grad(set_to_none=True)
            gm_acq = torch.zeros((len(x), ng), device=device)
            mf_acq = _acq_to_feat_mask(gm_acq, md, bm)
            for _ in range(bm.max_budget):
                sel_f = gdfs_m.selector(x, mf_acq)
                sel_g = torch.stack([sel_f[:, cols].mean(dim=1) for cols in bm.groups], dim=1)
                el = (1.0 - gm_acq) * gav
                lg_g = sel_g * el - 1e6 * (1.0 - el)
                no_el = el.sum(dim=1, keepdim=True) < 0.5
                lg_sf = torch.where(no_el, (1.0 - gm_acq) * 10.0, lg_g)
                g_soft = torch.max(gm_acq, RelaxedOneHotCategorical(float(temp), logits=lg_sf).rsample() * el)
                mf_soft = _acq_to_feat_mask(g_soft, md, bm)
                (F.cross_entropy(gdfs_m.predictor(x, mf_soft), y) / bm.max_budget).backward()
                hp = (lg_g + (1.0 - gm_acq) * 1e6).argmax(dim=-1)
                gm_acq = torch.max(gm_acq, F.one_hot(hp, ng).float() * el)
                mf_acq = _acq_to_feat_mask(gm_acq, md, bm)
            opt_g.step()
        gdfs_m.eval()
        with torch.no_grad():
            va_sc = _eval_val_obs_auc(gdfs_m, None, xs_va, xc_va, md_va, y_va, bm, "gdfs")
        if va_sc > best_g_val:
            best_g_val = va_sc
            best_g_st = {k: v.detach().cpu().clone() for k, v in gdfs_m.state_dict().items()}
    gdfs_m.load_state_dict(best_g_st)
    gdfs_m.eval()

    # 5. AACO_kNN on FixedMLP
    all_groups_bm = ((tuple(range(bm.num_free)),) + bm.groups) if bm.num_free > 0 else bm.groups
    costs_all = np.concatenate([[1.0], bm.costs]) if bm.num_free > 0 else bm.costs
    bm_wrap = BenchmarkSplit(
        name=bm.name, metric="auroc", num_con=bm.num_total, num_cat=0, most_categories=0,
        out_dim=2, groups=all_groups_bm, costs=costs_all, max_budget=bm.max_budget,
        sefa_config_num=7, dime_config_num=4, gdfs_config_num=3, fixed_config_num=7,
        X_train_std=bm.X_train_std, X_val_std=bm.X_val_std, X_test_std=None,
        X_train_cdf=bm.X_train_cdf, X_val_cdf=bm.X_val_cdf, X_test_cdf=None,
        y_train=bm.y_train, y_val=bm.y_val, y_test=None,
        M_train=bm.M_train_obs, M_val=bm.M_val_obs, M_test=None,
    )
    f_pol = OfficialBaselinePolicy("fixed_mlp", fixed_m, bm_wrap, use_cdf=False)
    aaco_pol = SamePredictorCounterfactualPolicy(f_pol, bm_wrap, mode="aaco_knn", seed=seed)

    return {
        "fixed_mlp": fixed_m,
        "fixed_scores": fixed_scores,
        "sefa": sefa_m,
        "dime": dime_m,
        "gdfs": gdfs_m,
        "aaco": aaco_pol,
    }


@torch.no_grad()
def _score_method_108(
    method: str,
    models: dict,
    xs: torch.Tensor,
    xc: torch.Tensor,
    mf: torch.Tensor,
    gm_acq: torch.Tensor,
    gav: torch.Tensor,
    bm: CausalMNARBenchmark,
    rem_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    el = (1.0 - gm_acq) * gav
    ng = bm.num_groups
    device = xs.device

    if method in ("LIBRA_Deconfounded", "LIBRA_NoDeconfound"):
        return models[method].score_groups(xs, xc, mf, gm_acq, gav, rem_steps=rem_steps)
    if method == "FixedMLP":
        fm = models["fixed_mlp"]
        probs = torch.cat([fm.predict(xs[i:i + 2048], mf[i:i + 2048]) for i in range(0, len(xs), 2048)], dim=0)
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
        sc = models["fixed_scores"].unsqueeze(0).expand(len(xs), -1)
        sm = torch.where(el > 0.5, sc, torch.full_like(sc, -1e9))
        prio = torch.where(el.max(dim=1).values > 0.5, ent, torch.full_like(ent, -1e9))
        return sm, prio
    if method == "AACO_kNN":
        aaco = models["aaco"]
        if bm.num_free > 0:
            gm_all = torch.cat([torch.ones((len(xs), 1), device=device), gm_acq], dim=1)
            gav_all = torch.cat([torch.ones((len(xs), 1), device=device), gav], dim=1)
            sc_all, _ = aaco.score_groups(xs, xc, mf, gm_all, gav_all, rem_steps=rem_steps)
            sc = sc_all[:, 1:]
        else:
            sc, _ = aaco.score_groups(xs, xc, mf, gm_acq, gav, rem_steps=rem_steps)
        sm = torch.where(el > 0.5, sc, torch.full_like(sc, -1e9))
        return sm, sm.max(dim=1).values
    if method == "SEFA":
        sm_m = models["sefa"]
        f_sc = torch.cat([sm_m.calculate_acquisition_scores(xc[i:i + 1024], mf[i:i + 1024]) for i in range(0, len(xc), 1024)], dim=0)
        f_sc = f_sc - f_sc.min(dim=1, keepdim=True).values
        g_sc = torch.stack([f_sc[:, cols].sum(dim=1) for cols in bm.groups], dim=1)
        sm = torch.where(el > 0.5, g_sc, torch.full_like(g_sc, -1e9))
        return sm, sm.max(dim=1).values
    if method == "DIME":
        dm = models["dime"]
        f_sc = torch.cat([dm.calculate_acquisition_scores(xs[i:i + 2048], mf[i:i + 2048]) for i in range(0, len(xs), 2048)], dim=0)
        f_sc = f_sc - f_sc.min(dim=1, keepdim=True).values
        g_sc = torch.stack([f_sc[:, cols].mean(dim=1) for cols in bm.groups], dim=1)
        sm = torch.where(el > 0.5, g_sc, torch.full_like(g_sc, -1e9))
        return sm, sm.max(dim=1).values
    if method == "GDFS":
        gm_m = models["gdfs"]
        f_sc = torch.cat([gm_m.calculate_acquisition_scores(xs[i:i + 2048], mf[i:i + 2048]) for i in range(0, len(xs), 2048)], dim=0)
        g_sc = torch.stack([f_sc[:, cols].sum(dim=1) for cols in bm.groups], dim=1)
        sm = torch.where(el > 0.5, g_sc, torch.full_like(g_sc, -1e9))
        return sm, sm.max(dim=1).values
    raise ValueError(f"Unknown method {method!r}")


@torch.no_grad()
def _predict_own_pos(
    method: str,
    models: dict,
    xs: torch.Tensor,
    xc: torch.Tensor,
    mf: torch.Tensor,
) -> np.ndarray:
    if method in ("LIBRA_Deconfounded", "LIBRA_NoDeconfound"):
        return models[method].predict_proba(xs, xc, mf)[:, 1].cpu().numpy()
    if method in ("FixedMLP", "AACO_kNN"):
        m = models["fixed_mlp"]
        return torch.cat([m.predict(xs[i:i + 2048], mf[i:i + 2048]) for i in range(0, len(xs), 2048)], dim=0)[:, 1].cpu().numpy()
    if method == "SEFA":
        m = models["sefa"]
        return torch.cat([m.predict(xc[i:i + 1024], mf[i:i + 1024]) for i in range(0, len(xc), 1024)], dim=0)[:, 1].cpu().numpy()
    if method == "DIME":
        m = models["dime"]
        return torch.cat([m.predict(xs[i:i + 2048], mf[i:i + 2048]) for i in range(0, len(xs), 2048)], dim=0)[:, 1].cpu().numpy()
    if method == "GDFS":
        m = models["gdfs"]
        return torch.cat([m.predict(xs[i:i + 2048], mf[i:i + 2048]) for i in range(0, len(xs), 2048)], dim=0)[:, 1].cpu().numpy()
    raise ValueError(f"Unknown method {method!r}")


@torch.no_grad()
def _eval_val_obs_auc(mod: nn.Module, libra_ag, xs, xc, md, y, bm: CausalMNARBenchmark, kind: str) -> float:
    models = {kind: mod}
    if kind == "dime":
        m_name = "DIME"
    elif kind == "gdfs":
        m_name = "GDFS"
    else:
        raise ValueError(kind)
    gav = _avail_groups(md, bm)
    gm = torch.zeros((len(xs), bm.num_groups), device=xs.device)
    mf = _acq_to_feat_mask(gm, md, bm)
    yn = y.cpu().numpy()
    vals = [float(roc_auc_score(yn, _predict_own_pos(m_name, models, xs, xc, mf)))]
    for st in range(bm.max_budget):
        sc, _ = _score_method_108(m_name, models, xs, xc, mf, gm, gav, bm, bm.max_budget - st)
        el = (1.0 - gm) * gav
        he = el.max(dim=1, keepdim=True).values > 0.5
        sf = torch.where(he, sc, (1.0 - gm) * 1e-3 - gm * 1e9)
        gm.scatter_(1, sf.argmax(dim=1, keepdim=True), 1.0)
        mf = _acq_to_feat_mask(gm, md, bm)
        vals.append(float(roc_auc_score(yn, _predict_own_pos(m_name, models, xs, xc, mf))))
    return float(sk_auc(np.arange(bm.max_budget + 1), np.asarray(vals)) / bm.max_budget)


@torch.no_grad()
def evaluate_causal_mnar_worlds(
    method: str,
    models: dict,
    clean_ref: DualScaleCrossResPredictor,
    bm: CausalMNARBenchmark,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate ANY acquisition policy under BOTH:
       - World A (Observational Retrospective Replay using M_test_obs & own observational predictor)
       - World B (Prospective Interventional do(acquire) using M_test_do & independent clean_ref predictor)
    """
    xs_o = bm.X_test_obs_std.to(device)
    xc_o = bm.X_test_obs_cdf.to(device)
    md_o = bm.M_test_obs.to(device)
    gav_o = _avail_groups(md_o, bm)

    xs_t = bm.X_test_true_std.to(device)
    xc_t = bm.X_test_true_cdf.to(device)
    xs_clean_t = bm.X_clean_test_std.to(device)
    xc_clean_t = bm.X_clean_test_cdf.to(device)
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
                return clean_ref.predict_proba(xs_clean_t, xc_clean_t, m_feat)[:, 1].cpu().numpy()
            return _predict_own_pos(method, models, xs, xc, m_feat)

        auroc_curve = [float(roc_auc_score(y_np, eval_probs(mf)))]
        auprc_curve = [float(average_precision_score(y_np, eval_probs(mf)))]
        picks_list = []
        for st in range(bm.max_budget):
            sc, _ = _score_method_108(method, models, xs, xc, mf, gm, gav, bm, bm.max_budget - st)
            el = (1.0 - gm) * gav
            he = el.max(dim=1, keepdim=True).values > 0.5
            sf = torch.where(he, sc, (1.0 - gm) * 1e-3 - gm * 1e9)
            pk = sf.argmax(dim=1)
            picks_list.append(pk.cpu().numpy())
            gm.scatter_(1, pk.unsqueeze(1), 1.0)
            mf = _acq_to_feat_mask(gm, md, bm)
            pr = eval_probs(mf)
            auroc_curve.append(float(roc_auc_score(y_np, pr)))
            auprc_curve.append(float(average_precision_score(y_np, pr)))

        picks_arr = np.stack(picks_list, axis=1)  # [N, B]
        seq_auc = float(sk_auc(np.arange(bm.max_budget + 1), np.asarray(auroc_curve)) / bm.max_budget)
        e5 = min(5, bm.max_budget)
        diag_rate_k1 = float(100.0 * np.mean(np.isin(picks_arr[:, 0], list(diag_set))))
        spur_rate_k1 = float(100.0 * np.mean(np.isin(picks_arr[:, 0], list(spur_set))))
        spur_rate_early5 = float(100.0 * np.mean(np.isin(picks_arr[:, :e5], list(spur_set))))
        diag_rate_all = float(100.0 * np.mean(np.isin(picks_arr, list(diag_set))))
        spur_rate_all = float(100.0 * np.mean(np.isin(picks_arr, list(spur_set))))

        # Shared-Quota 50% from baseline partial context (using heterogeneous MCAR 1-group partial context)
        gen_q = torch.Generator(device="cpu").manual_seed(9000 + bm.seed)
        mg_base = torch.zeros((len(xs), ng), device=device)
        if ng >= 4:
            # Give each patient 1 random available initial test as partial context
            rnd = torch.rand((len(xs), ng), generator=gen_q).to(device) * gav - 10.0 * (1.0 - gav)
            has_i = gav.max(dim=1).values > 0.5
            mg_base.scatter_(1, rnd.argmax(dim=1, keepdim=True), has_i.float().unsqueeze(1))
        mf_b = _acq_to_feat_mask(mg_base, md, bm)
        sc_q, prio = _score_method_108(method, models, xs, xc, mf_b, mg_base, gav, bm, rem_steps=1)
        el_q = (1.0 - mg_base) * gav
        he_q = el_q.max(dim=1).values > 0.5
        order = torch.where(he_q, prio, torch.full_like(prio, -1e12)).argsort(descending=True)
        q_int = min(int(round(0.50 * len(xs))), int(he_q.sum().item()))
        sel = order[:q_int]
        ch_q = sc_q.argmax(dim=1)
        mg_q50 = mg_base.clone()
        mg_q50[sel, ch_q[sel]] = 1.0
        q50_auroc = float(roc_auc_score(y_np, eval_probs(_acq_to_feat_mask(mg_q50, md, bm))))
        q50_auprc = float(average_precision_score(y_np, eval_probs(_acq_to_feat_mask(mg_q50, md, bm))))
        q50_spur_rate = float(100.0 * np.mean(np.isin(ch_q[sel].cpu().numpy(), list(spur_set))))

        return {
            "seq_auc": seq_auc,
            "auroc_k1": auroc_curve[1],
            "auroc_early5": auroc_curve[e5],
            "auroc_k_final": auroc_curve[-1],
            "auprc_k1": auprc_curve[1],
            "auprc_k_final": auprc_curve[-1],
            "q50_auroc": q50_auroc,
            "q50_auprc": q50_auprc,
            "diag_rate_k1_pct": diag_rate_k1,
            "spur_rate_k1_pct": spur_rate_k1,
            "spur_rate_early5_pct": spur_rate_early5,
            "diag_rate_all_pct": diag_rate_all,
            "spur_rate_all_pct": spur_rate_all,
            "q50_spur_rate_pct": q50_spur_rate,
        }

    w_a = rollout_world(xs_o, xc_o, md_o, gav_o, eval_clean=False)
    w_b = rollout_world(xs_t, xc_t, md_do, gav_do, eval_clean=True)
    # Also evaluate own observational predictor under prospective do(acquire) to expose mask-shift danger!
    w_b_own = rollout_world(xs_t, xc_t, md_do, gav_do, eval_clean=False)

    out = {}
    for k, v in w_a.items():
        out[f"worldA_obs_{k}"] = v
    for k, v in w_b.items():
        out[f"worldB_do_clean_{k}"] = v
    for k in ("seq_auc", "auroc_k1", "auroc_k_final", "q50_auroc"):
        out[f"worldB_do_own_{k}"] = w_b_own[k]
    return out
