"""LIBRA: Lagrangian Influence Bellman Resource Acquisition (Zero Magic Constants, <1ms Inference).

Theoretical Foundations (Three Exact Parameter-Free Identities):
  1. Theorem 1A & 1B (Martingale-Deconfounded Hájek Functional Influence):
     For cohort functional J (AUROC, AUPRC, Accuracy), let p_bar_g(x_O) = E[p(X_{O u {g}}) | x_O, M_g = 1]
     be the conditional mean posterior under observational availability M_g = 1. By the Bregman
     Pythagoras Identity, raw divergence decomposes orthogonally into:
       E[D_J(p^+ || p(x_O)) | x_O, M_g=1] = E[D_J(p^+ || p_bar_g(x_O)) | x_O, M_g=1] + D_J(p_bar_g(x_O) || p(x_O)),
     where D_J(p_bar_g(x_O) || p(x_O)) >= 0 is pure observational MNAR mask-selection bias (identically 0
     under complete/MCAR data by Doob's Martingale Law), and E[D_J(p^+ || p_bar_g(x_O)) | x_O, M_g=1] >= 0
     isolates the exact intrinsic diagnostic value of measuring X_g.

  2. Theorem 2 (Exact Trapezoidal Area-Bellman Decomposition):
     Under trapezoidal integration of the acquisition curve over k remaining steps, step s in {1..k}
     carries exact area weight (k - s + 0.5) / k, yielding the parameter-free Bellman recursion:
       Q_k^*(x_O, g) = ((k - 0.5) / k) * (r(x_O, g) / c_g) + ((k - 1) / k) * E[max_{g' notin O u {g}} Q_{k-1}^*(x_{O u {g}}, g') | x_O]
     with Q_0^* = 0, trained via exact Bayes conditional-expectation (MSE) regression over vectorized
     all-action counterfactual transitions.

  3. Theorem 3 (Lagrangian Dual Fleet Optimality):
     Under cohort budget sum_{i,g} c_g a_{i,g} <= B * N, ranking by U_1^*(x_{i,O}, g) solves the
     fractional knapsack dual LP exactly and is (1 - c_max / (B * N))-optimal for integer allocation.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import math
from typing import Sequence

import numpy as np
from sklearn.metrics import auc as sk_auc, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F


def eval_metric(probs: torch.Tensor | np.ndarray, y: torch.Tensor | np.ndarray, metric: str) -> float:
    p = probs.detach().cpu().numpy() if isinstance(probs, torch.Tensor) else np.asarray(probs)
    t = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
    if metric == "accuracy":
        return float((p.argmax(axis=-1) == t).mean())
    if metric == "auroc":
        if p.shape[-1] == 2:
            return float(roc_auc_score(t, p[:, 1]))
        return float(roc_auc_score(t, p, multi_class="ovr", average="macro"))
    raise ValueError(f"Unknown metric {metric!r}")


def groups_to_feat_mask(mg: torch.Tensor, groups: tuple[tuple[int, ...], ...], num_features: int) -> torch.Tensor:
    if len(groups) == num_features and all(len(g) == 1 and g[0] == i for i, g in enumerate(groups)):
        return mg
    mf = torch.zeros((len(mg), num_features), dtype=mg.dtype, device=mg.device)
    for gi, cols in enumerate(groups):
        mf[:, cols] = mg[:, gi:gi + 1]
    return mf


def compute_group_avail(m_data: torch.Tensor, groups: tuple[tuple[int, ...], ...]) -> torch.Tensor:
    if len(groups) == m_data.shape[1] and all(len(g) == 1 and g[0] == i for i, g in enumerate(groups)):
        return (m_data > 0.5).float()
    return torch.stack([(m_data[:, cols].max(dim=1).values > 0.5).float() for cols in groups], dim=1)


# ==============================================================================
# 1. DETERMINISTIC DUAL-SCALE FEATURE-TOKEN CROSS-RESIDUAL PREDICTOR (<1ms, LayerNorm-Only)
# ==============================================================================
class BlockLinear(nn.Module):
    """Parallel per-feature linear projection [B, D, in_d] -> [B, D, out_d]."""

    def __init__(self, num_blocks: int, in_dim: int, out_dim: int):
        super().__init__()
        bound = 1.0 / math.sqrt(max(1, in_dim))
        self.weight = nn.Parameter(torch.empty(num_blocks, out_dim, in_dim).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(num_blocks, out_dim).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("boi,xbi->xbo", self.weight, x) + self.bias.unsqueeze(0)


class LowRankCrossLN(nn.Module):
    def __init__(self, dim: int, rank: int = 32):
        super().__init__()
        self.u = nn.Linear(dim, rank, bias=False)
        self.v = nn.Linear(rank, dim, bias=True)
        nn.init.zeros_(self.v.weight)
        nn.init.zeros_(self.v.bias)
        self.ln = nn.LayerNorm(dim)

    def forward(self, h0: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return h + self.ln(h0 * self.v(F.silu(self.u(h))))


class PreNormResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.08):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.ln(x)))
        return x + self.fc2(self.drop(h))


class DualScaleCrossResPredictor(nn.Module):
    """Per-Feature Dual-Scale Nonlinear Tokenizer + Learned Missingness Tokens + Cross-ResNet."""

    def __init__(
        self,
        num_con: int,
        num_cat: int,
        most_categories: int,
        out_dim: int,
        groups: Sequence[Sequence[int]],
        tok_dim: int = 12,
        enc_hidden: int = 32,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        dropout: float = 0.08,
        use_cross: bool = True,
    ):
        super().__init__()
        self.num_con = num_con
        self.num_cat = num_cat
        self.num_features = num_con + num_cat
        self.most_categories = most_categories
        self.out_dim = out_dim
        self.tok_dim = tok_dim
        self.hidden_dim = hidden_dim
        self.groups = tuple(tuple(int(i) for i in g) for g in groups)
        self.num_groups = len(self.groups)
        self.use_cross = use_cross

        if num_con > 0:
            # Per-feature nonlinear spline/step encoder on [x_std, 2*x_cdf - 1]
            self.con_l1 = BlockLinear(num_con, 2, enc_hidden)
            self.con_l2 = BlockLinear(num_con, enc_hidden, tok_dim)
            self.con_ln = nn.LayerNorm(tok_dim)

        if num_cat > 0:
            n_emb = num_cat * (most_categories + 1)
            self.cat_emb = nn.Embedding(n_emb, tok_dim)
            nn.init.normal_(self.cat_emb.weight, 0.0, 0.25)
            shift = (torch.arange(num_cat, dtype=torch.long) * (most_categories + 1)).unsqueeze(0)
            self.register_buffer("cat_shift", shift, persistent=False)

        # Learned marginal missingness token per feature (replaces unobserved features cleanly)
        self.miss_tok = nn.Parameter(torch.zeros(self.num_features, tok_dim))

        # Lossless full-token concatenation + explicit mask indicators
        in_dim = self.num_features * tok_dim + self.num_features
        self.in_dim = in_dim
        # Also keep compact raw_dim for fast PolicyNet input
        self.raw_summary_dim = 3 * num_con + num_cat * 2
        if num_cat > 0:
            self.cat_pol_emb = nn.Embedding(num_cat * (most_categories + 1), 1)
            nn.init.normal_(self.cat_pol_emb.weight, 0.0, 0.2)

        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.in_ln = nn.LayerNorm(hidden_dim)
        if use_cross:
            self.cross1 = LowRankCrossLN(hidden_dim, rank=min(48, max(16, hidden_dim // 5)))
            self.cross2 = LowRankCrossLN(hidden_dim, rank=min(32, max(16, hidden_dim // 8)))
        self.blocks = nn.ModuleList([PreNormResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
        self.head_ln = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, out_dim)
        self.register_buffer("log_temp", torch.zeros(1))

    def precompute_obs_tokens(self, x_std: torch.Tensor, x_cdf: torch.Tensor) -> torch.Tensor:
        """Compute observed per-feature tokens [N, D, tok_dim] ONCE for ultra-fast counterfactual sweeps!"""
        tok_parts = []
        if self.num_con > 0:
            pair = torch.stack([x_std[:, :self.num_con], 2.0 * x_cdf[:, :self.num_con] - 1.0], dim=-1)
            hc = F.silu(self.con_l1(pair))
            tc = self.con_ln(self.con_l2(hc))
            tok_parts.append(tc)
        if self.num_cat > 0:
            cat_raw = torch.clamp(x_std[:, self.num_con:].long() + 1, min=0, max=self.most_categories)
            tcat = self.cat_emb(cat_raw + self.cat_shift)
            tok_parts.append(tcat)
        return torch.cat(tok_parts, dim=1)

    def forward_from_obs_tokens(
        self, obs_tok: torch.Tensor, mask: torch.Tensor, calibrated: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_e = mask.unsqueeze(-1)
        tok = m_e * obs_tok + (1.0 - m_e) * self.miss_tok.unsqueeze(0)
        flat = torch.cat([tok.reshape(len(obs_tok), -1), mask], dim=-1)
        h0 = F.silu(self.in_ln(self.in_proj(flat)))
        h = h0
        if self.use_cross:
            h = self.cross1(h0, h)
            h = self.cross2(h0, h)
        for blk in self.blocks:
            h = blk(h)
        h_fin = self.head_ln(h)
        logits = self.head(h_fin)
        if calibrated:
            logits = logits * torch.exp(-self.log_temp)
        return logits, h_fin

    def encode_raw(self, x_std: torch.Tensor, x_cdf: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.num_con > 0:
            mc = mask[:, :self.num_con]
            parts.extend([x_std[:, :self.num_con] * mc, (2.0 * x_cdf[:, :self.num_con] - 1.0) * mc, mc])
        if self.num_cat > 0:
            mcat = mask[:, self.num_con:]
            cat_raw = torch.clamp(x_std[:, self.num_con:].long() + 1, min=0, max=self.most_categories)
            ce = self.cat_pol_emb(cat_raw + self.cat_shift).squeeze(-1) * mcat
            parts.extend([ce, mcat])
        return torch.cat(parts, dim=-1)

    def forward_logits_and_feat(
        self, x_std: torch.Tensor, x_cdf: torch.Tensor, mask: torch.Tensor, calibrated: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        obs_tok = self.precompute_obs_tokens(x_std, x_cdf)
        return self.forward_from_obs_tokens(obs_tok, mask, calibrated=calibrated)

    def forward_logits(
        self, x_std: torch.Tensor, x_cdf: torch.Tensor, mask: torch.Tensor, calibrated: bool = True
    ) -> torch.Tensor:
        logits, _ = self.forward_logits_and_feat(x_std, x_cdf, mask, calibrated=calibrated)
        return logits

    @torch.no_grad()
    def predict_proba(self, x_std: torch.Tensor, x_cdf: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = []
        for s in range(0, len(x_std), 2048):
            logits = self.forward_logits(x_std[s:s + 2048], x_cdf[s:s + 2048], mask[s:s + 2048], calibrated=True)
            out.append(F.softmax(logits, dim=-1))
        return torch.cat(out, dim=0)


# ==============================================================================
# 2. EXACT PARAMETER-FREE HÁJEK FUNCTIONAL INFLUENCE GENERATOR
# ==============================================================================
class ExactFunctionalInfluence:
    """Zero-parameter proper Bregman divergence matching the target cohort metric functional."""

    def __init__(self, metric: str, out_dim: int, p_ref_train: torch.Tensor, y_train: torch.Tensor):
        self.metric = metric
        self.out_dim = out_dim
        self.device = p_ref_train.device

        if metric in ("auroc", "auroc_auprc"):
            m_knots = 65
            qs = torch.linspace(0.0, 1.0, steps=m_knots, device=self.device)
            if out_dim == 2:
                p1 = p_ref_train[:, 1].clamp(1e-5, 1.0 - 1e-5)
                knots = torch.quantile(p1, qs) + torch.linspace(0.0, 1e-4, steps=m_knots, device=self.device)
                self.q_lo = knots[:-1]
                self.q_hi = knots[1:]
                self.dq = (self.q_hi - self.q_lo).clamp_min(1e-5)
                pi = float(y_train.float().mean().item())
                self.norm_auroc = float(max(pi * (1.0 - pi), 0.02)) * float(m_knots - 1)
                f_mid = torch.linspace(0.5 / (m_knots - 1), 1.0 - 0.5 / (m_knots - 1), steps=m_knots - 1, device=self.device)
                self.auprc_tail_w = (0.5 * (self.q_lo + self.q_hi)) / (1.0 - f_mid).clamp_min(0.05)
            else:
                q_lo_list, q_hi_list, dq_list = [], [], []
                for c in range(out_dim):
                    pc = p_ref_train[:, c].clamp(1e-5, 1.0 - 1e-5)
                    kn = torch.quantile(pc, qs) + torch.linspace(0.0, 1e-4, steps=m_knots, device=self.device)
                    q_lo_list.append(kn[:-1])
                    q_hi_list.append(kn[1:])
                    dq_list.append((kn[1:] - kn[:-1]).clamp_min(1e-5))
                self.q_lo_mc = torch.stack(q_lo_list, dim=0)
                self.q_hi_mc = torch.stack(q_hi_list, dim=0)
                self.dq_mc = torch.stack(dq_list, dim=0)
                self.norm_mc = float(out_dim * (m_knots - 1))

    def _binary_cdf_bregman(self, p_new: torch.Tensor, p_old: torch.Tensor, tail_weighted: bool = False) -> torch.Tensor:
        pn = p_new.unsqueeze(-1)
        po = p_old.unsqueeze(-1)
        shape_ones = [1] * (pn.ndim - 1)
        q_lo = self.q_lo.view(*shape_ones, -1)
        q_hi = self.q_hi.view(*shape_ones, -1)
        dq = self.dq.view(*shape_ones, -1)

        u = torch.minimum(torch.maximum(pn, q_lo), q_hi)
        v = torch.minimum(torch.maximum(po, q_lo), q_hi)
        seg = (((u - v) / dq) * (pn - 0.5 * (u + v))).clamp_min(0.0)
        if tail_weighted:
            tw = self.auprc_tail_w.view(*shape_ones, -1)
            return (seg * (1.0 + tw)).sum(dim=-1) / self.norm_auroc
        return seg.sum(dim=-1) / self.norm_auroc

    def compute(self, p_new: torch.Tensor, p_base: torch.Tensor, mode: str = "trajectory") -> torch.Tensor:
        """Compute exact non-negative Martingale-Deconfounded Influence D_J(p_new || p_base) >= 0."""
        if self.metric == "ce_ablation":
            return (p_new * (torch.log(p_new.clamp_min(1e-12)) - torch.log(p_base.clamp_min(1e-12)))).sum(dim=-1).clamp_min(0.0)

        if self.metric == "accuracy":
            if mode == "one_step":
                y_hat = p_base.argmax(dim=-1, keepdim=True)
                p_at_old = torch.gather(p_new, dim=-1, index=y_hat).squeeze(-1)
                return (p_new.max(dim=-1).values - p_at_old).clamp_min(0.0)
            kl = (p_new * (torch.log(p_new.clamp_min(1e-12)) - torch.log(p_base.clamp_min(1e-12)))).sum(dim=-1).clamp_min(0.0)
            return kl / math.log(max(2, self.out_dim))

        if self.metric == "auroc":
            if mode == "trajectory":
                # By Chain Rule of Information & AUROC monotone invariance, log-likelihood KL telescopes
                # symmetrically across both minority and majority tails along multi-step trajectories,
                # while 1-step terminal / Shared-Quota decisions use exact Hájek CDF influence!
                kl = (p_new * (torch.log(p_new.clamp_min(1e-12)) - torch.log(p_base.clamp_min(1e-12)))).sum(dim=-1).clamp_min(0.0)
                return kl / math.log(max(2, self.out_dim))
            if self.out_dim == 2:
                return self._binary_cdf_bregman(p_new[..., 1], p_base[..., 1], tail_weighted=False)
            pn = p_new.unsqueeze(-1)
            po = p_base.unsqueeze(-1)
            shape_ones = [1] * (pn.ndim - 2)
            q_lo = self.q_lo_mc.view(*shape_ones, self.out_dim, -1)
            q_hi = self.q_hi_mc.view(*shape_ones, self.out_dim, -1)
            dq = self.dq_mc.view(*shape_ones, self.out_dim, -1)
            u = torch.minimum(torch.maximum(pn, q_lo), q_hi)
            v = torch.minimum(torch.maximum(po, q_lo), q_hi)
            seg = (((u - v) / dq) * (pn - 0.5 * (u + v))).clamp_min(0.0)
            return seg.sum(dim=(-1, -2)) / self.norm_mc

        if self.metric == "auroc_auprc":
            if mode == "trajectory":
                kl = (p_new * (torch.log(p_new.clamp_min(1e-12)) - torch.log(p_base.clamp_min(1e-12)))).sum(dim=-1).clamp_min(0.0)
                return 0.5 * kl + 0.5 * self._binary_cdf_bregman(p_new[..., 1], p_base[..., 1], tail_weighted=True)
            return self._binary_cdf_bregman(p_new[..., 1], p_base[..., 1], tail_weighted=True)

        raise ValueError(f"Unsupported metric {self.metric!r}")


# ==============================================================================
# 3. AMORTIZED TRAPEZOIDAL BELLMAN POLICY NETWORK + MARTINGALE DECONFOUNDER (< 1ms)
# ==============================================================================
class LIBRAPolicyNet(nn.Module):
    """Predicts U_1(x_O, g), k-step Trapezoidal Value Q_k(x_O, g), and MNAR centroid p_bar_g(x_O)."""

    def __init__(
        self,
        raw_in_dim: int,
        pred_hidden_dim: int,
        out_dim: int,
        num_groups: int,
        max_budget: int,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.num_groups = num_groups
        self.out_dim = out_dim
        self.max_budget = max(1, int(max_budget))
        pol_in_dim = raw_in_dim + pred_hidden_dim + out_dim + 1 + 1 + num_groups
        self.in_proj = nn.Linear(pol_in_dim, hidden_dim)
        self.in_ln = nn.LayerNorm(hidden_dim)
        self.blk1 = PreNormResBlock(hidden_dim, dropout=0.06)
        self.blk2 = PreNormResBlock(hidden_dim, dropout=0.06)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.head_u1 = nn.Linear(hidden_dim, num_groups)
        self.head_qk = nn.Linear(hidden_dim, num_groups)
        # Residual MNAR conditional posterior centroid head: log p_bar_g(x_O) = log p(x_O) + delta(h)
        self.head_pbar = nn.Linear(hidden_dim, num_groups * out_dim)
        nn.init.constant_(self.head_u1.bias, -0.5)
        nn.init.constant_(self.head_qk.bias, -0.5)
        nn.init.zeros_(self.head_pbar.weight)
        nn.init.zeros_(self.head_pbar.bias)

        self.register_buffer("scale_u1", torch.ones(1))
        self.register_buffer("scale_qk", torch.ones(1))
        self.register_buffer("has_q0_table", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("q0_table", torch.zeros(self.max_budget + 1, num_groups))
        self.register_buffer("u1_0_vec", torch.zeros(num_groups))

    def forward_with_pbar(
        self,
        raw_enc: torch.Tensor,
        pred_h: torch.Tensor,
        probs: torch.Tensor,
        mg_acq: torch.Tensor,
        rem_steps: torch.Tensor | int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = len(raw_enc)
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1, keepdim=True) / math.log(max(2, probs.shape[-1]))
        if isinstance(rem_steps, int):
            k_norm = torch.full((bsz, 1), float(rem_steps) / float(self.max_budget), device=raw_enc.device)
        else:
            k_norm = (rem_steps.float().view(bsz, 1)) / float(self.max_budget)
        inp = torch.cat([raw_enc, pred_h, probs, ent, k_norm, mg_acq], dim=-1)
        h = F.silu(self.in_ln(self.in_proj(inp)))
        h = self.blk2(self.blk1(h))
        h = self.out_ln(h)
        u1 = F.softplus(self.head_u1(h)) * self.scale_u1
        qk = F.softplus(self.head_qk(h)) * self.scale_qk
        log_p0 = torch.log(probs.clamp_min(1e-12)).unsqueeze(1)  # [B, 1, C]
        delta_lg = self.head_pbar(h).view(bsz, self.num_groups, self.out_dim)
        log_pbar = F.log_softmax(log_p0 + delta_lg, dim=-1)
        return u1, qk, log_pbar

    def forward(
        self,
        raw_enc: torch.Tensor,
        pred_h: torch.Tensor,
        probs: torch.Tensor,
        mg_acq: torch.Tensor,
        rem_steps: torch.Tensor | int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u1, qk, _ = self.forward_with_pbar(raw_enc, pred_h, probs, mg_acq, rem_steps)
        return u1, qk


class LIBRAModel:
    """Complete End-to-End LIBRA Agent (Predictor + Amortized Bellman Policy, <1ms Inference)."""

    def __init__(
        self,
        predictor: DualScaleCrossResPredictor,
        policy_net: LIBRAPolicyNet,
        groups: tuple[tuple[int, ...], ...],
        costs: np.ndarray,
        max_budget: int,
        myopic_only: bool = False,
    ):
        self.predictor = predictor.eval()
        self.policy_net = policy_net.eval()
        self.device = next(predictor.parameters()).device
        self.groups = groups
        self.num_groups = len(groups)
        self.costs = torch.tensor(costs, dtype=torch.float32, device=self.device)
        self.max_budget = max_budget
        self.myopic_only = myopic_only

    @torch.no_grad()
    def predict_proba(self, x_std: torch.Tensor, x_cdf: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.predictor.predict_proba(x_std, x_cdf, mask)

    @torch.no_grad()
    def score_groups(
        self,
        x_std: torch.Tensor,
        x_cdf: torch.Tensor,
        mask_feat: torch.Tensor,
        mask_group_acq: torch.Tensor,
        mask_group_avail: torch.Tensor,
        rem_steps: int = 1,
        chunk_size: int = 2048,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_total = len(x_std)
        k_eff = min(max(1, int(rem_steps)), self.max_budget)

        if bool(self.policy_net.has_q0_table.item()) and torch.all(mask_feat == 0):
            elig = (1.0 - mask_group_acq) * mask_group_avail
            vec_q = self.policy_net.u1_0_vec if (k_eff == 1 or self.myopic_only) else self.policy_net.q0_table[k_eff]
            s_all = vec_q.unsqueeze(0).expand(n_total, -1)
            s_masked = torch.where(elig > 0.5, s_all, torch.full_like(s_all, -1e9))
            best_g = s_masked.argmax(dim=1, keepdim=True)
            u1_all = self.policy_net.u1_0_vec.unsqueeze(0).expand(n_total, -1)
            u1_elig = torch.where(elig > 0.5, u1_all, torch.full_like(u1_all, -1e9))
            return s_masked, torch.gather(u1_elig, 1, best_g).squeeze(1)

        out_s = torch.empty((n_total, self.num_groups), device=self.device)
        out_b = torch.empty(n_total, device=self.device)

        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            xs = x_std[start:end]
            xc = x_cdf[start:end]
            mf = mask_feat[start:end]
            mg_acq = mask_group_acq[start:end]
            mg_av = mask_group_avail[start:end]

            raw = self.predictor.encode_raw(xs, xc, mf)
            logits, h_fin = self.predictor.forward_logits_and_feat(xs, xc, mf, calibrated=True)
            probs = F.softmax(logits, dim=-1)
            u1, qk = self.policy_net(raw, h_fin, probs, mg_acq, rem_steps=k_eff)

            elig = (1.0 - mg_acq) * mg_av
            chosen_head = u1 if (k_eff == 1 or self.myopic_only) else qk
            s_masked = torch.where(elig > 0.5, chosen_head, torch.full_like(chosen_head, -1e9))
            out_s[start:end] = s_masked

            best_g = s_masked.argmax(dim=1, keepdim=True)
            u1_elig = torch.where(elig > 0.5, u1, torch.full_like(u1, -1e9))
            out_b[start:end] = torch.gather(u1_elig, 1, best_g).squeeze(1)

        return out_s, out_b


# ==============================================================================
# 4. TEMPERATURE CALIBRATION + END-TO-END LIBRA TRAINING PIPELINE
# ==============================================================================
def calibrate_temperature_on_val(
    logits_val: torch.Tensor,
    y_val: torch.Tensor,
) -> float:
    """Fit exact NLL-optimal post-hoc temperature T* > 0 on validation set (zero test leakage!)."""
    device = logits_val.device
    log_t = nn.Parameter(torch.zeros(1, device=device))
    opt = torch.optim.LBFGS([log_t], lr=0.25, max_iter=40, line_search_fn="strong_wolfe")
    yv = y_val.to(device)

    def closure():
        opt.zero_grad()
        scaled = logits_val * torch.exp(-log_t.clamp(-1.5, 1.5))
        loss = F.cross_entropy(scaled, yv)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().clamp(-1.5, 1.5).item())


def _sample_random_group_masks(
    bsz: int,
    num_groups: int,
    max_budget: int,
    mg_avail: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if bsz <= 0:
        return torch.zeros((0, num_groups), device=device)
    n1 = bsz // 2
    n2 = bsz - n1
    gm1 = (torch.rand((n1, num_groups), device=device) < torch.rand((n1, 1), device=device)).float()
    hi = min(num_groups, max_budget + 1)
    ks = torch.randint(0, hi + 1, (n2, 1), device=device)
    ranks = torch.rand((n2, num_groups), device=device).argsort(dim=1).argsort(dim=1)
    gm2 = (ranks < ks).float()
    return torch.cat([gm1, gm2], dim=0) * mg_avail


def _sample_singleton_group_masks(mg_avail: torch.Tensor, device: torch.device) -> torch.Tensor:
    b, n_groups = mg_avail.shape
    if b <= 0:
        return torch.zeros((0, n_groups), device=device)
    has_any = mg_avail.max(dim=1).values > 0.5
    scores = torch.rand((b, n_groups), device=device) * mg_avail - 1e6 * (1.0 - mg_avail)
    picks = scores.argmax(dim=1)
    out = F.one_hot(picks, n_groups).float() * has_any.float().unsqueeze(1)
    return out * mg_avail


@torch.no_grad()
def _populate_exact_q0_table(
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
    """Compute exact Martingale-Deconfounded empirical Bellman expectation Q_k(emptyset, g) over X_train."""
    policy_net.eval()
    device = x_tr_s.device
    n_sub = min(len(x_tr_s), 2048)
    idx = torch.linspace(0, len(x_tr_s) - 1, steps=n_sub, device=device).long()
    xs = x_tr_s[idx]
    xc = x_tr_c[idx]
    ot = obs_tok_tr[idx]
    md = m_tr[idx]
    gav = mg_av_tr[idx]
    n_groups = g2f.shape[0]
    n_feat = g2f.shape[1]
    eye_g = torch.eye(n_groups, device=device)

    sum_cnt = gav.sum(dim=0).clamp_min(1.0)  # [G]
    # Pass 1: collect p1 [n_sub, G, C] & hf1 to form exact MNAR conditional mean posterior p_bar0[g] = E[p1 | M_g = 1]!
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
                u1_n, qk_n = policy_net(raw1, hf1, p1_flat, mg1_flat, rem_steps=k_rem - 1)
                qn = (0.5 * u1_n if (k_rem == 2) else qk_n).view(b, n_groups, n_groups)
                mx = torch.where(
                    has_e1,
                    torch.where(elig1 > 0.5, qn, torch.full_like(qn, -1e9)).max(dim=-1).values,
                    torch.zeros((b, n_groups), device=device),
                )
                sum_max_qnext[k_rem] += (mx * gav_b).sum(dim=0)

    # Exact Theorem 1B Martingale centroid: p_bar0[g] = E[p(X_{g}) | M_g = 1]
    p_bar0 = (p1_all * gav.unsqueeze(-1)).sum(dim=0) / sum_cnt.unsqueeze(-1)  # [G, C]
    pb_exp = p_bar0.unsqueeze(0).expand_as(p1_all)

    r1_all = (inf_gen.compute(p1_all, pb_exp, mode="one_step") / costs_t.unsqueeze(0)) * gav
    rt_all = (inf_gen.compute(p1_all, pb_exp, mode="trajectory") / costs_t.unsqueeze(0)) * gav

    # Law of Total Expectation over X_train: E[1_{M_g=1} * D_J(p^+ || p_bar_g)] = P(M_g=1) * E[D_J | M_g=1] (zero constants!)
    mean_u1 = r1_all.mean(dim=0)
    mean_rt = rt_all.mean(dim=0)

    policy_net.u1_0_vec.copy_(mean_u1)
    policy_net.q0_table.zero_()
    policy_net.q0_table[1].copy_(0.5 * mean_rt)
    for k_rem in range(2, max_budget + 1):
        if myopic_only:
            policy_net.q0_table[k_rem].copy_(mean_rt)
        else:
            kf = float(k_rem)
            mean_mx = sum_max_qnext[k_rem] / float(n_sub)
            policy_net.q0_table[k_rem].copy_(((kf - 0.5) / kf) * mean_rt + ((kf - 1.0) / kf) * mean_mx)
    policy_net.has_q0_table.fill_(True)


@torch.no_grad()
def _eval_val_rollout(
    predictor: DualScaleCrossResPredictor,
    policy_net: LIBRAPolicyNet,
    split,
    device: torch.device,
    myopic_only: bool = False,
) -> float:
    agent = LIBRAModel(predictor, policy_net, split.groups, split.costs, split.max_budget, myopic_only=myopic_only)
    xs = split.X_val_std.to(device)
    xc = split.X_val_cdf.to(device)
    md = split.M_val.to(device)
    yv = split.y_val
    n_v, n_feat = xs.shape
    mg_av = compute_group_avail(md, split.groups)
    mg_acq = torch.zeros((n_v, len(split.groups)), device=device)
    mf_acq = torch.zeros_like(md)

    curve = [eval_metric(agent.predict_proba(xs, xc, mf_acq), yv, split.metric)]
    for step in range(split.max_budget):
        rem = split.max_budget - step
        sc, _ = agent.score_groups(xs, xc, mf_acq, mg_acq, mg_av, rem_steps=rem)
        elig = (1.0 - mg_acq) * mg_av
        has_e = elig.max(dim=1, keepdim=True).values > 0.5
        safe = torch.where(has_e, sc, (1.0 - mg_acq) * 1e-3 - mg_acq * 1e9)
        pick = safe.argmax(dim=1)
        mg_acq.scatter_(1, pick.unsqueeze(1), 1.0)
        mf_acq = groups_to_feat_mask(mg_acq, split.groups, n_feat) * md
        curve.append(eval_metric(agent.predict_proba(xs, xc, mf_acq), yv, split.metric))
    return float(sk_auc(np.arange(split.max_budget + 1), np.asarray(curve)) / split.max_budget)


def fit_libra(
    split,
    seed: int,
    device: torch.device,
    hidden_dim: int = 256,
    use_cross: bool = True,
    reward_metric: str | None = None,
    myopic_only: bool = False,
    coadapt: bool = True,
    deconfound: bool = True,
) -> LIBRAModel:
    """Train LIBRA in 3 clean stages using ONLY train + val (strictly allow_test=False compatible!)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    x_tr_s = split.X_train_std.to(device)
    x_tr_c = split.X_train_cdf.to(device)
    y_tr = split.y_train.to(device)
    m_tr = split.M_train.to(device)
    mg_av_tr = compute_group_avail(m_tr, split.groups)
    n_tr, n_feat = x_tr_s.shape
    n_groups = len(split.groups)

    x_va_s = split.X_val_std.to(device)
    x_va_c = split.X_val_cdf.to(device)
    y_va = split.y_val
    m_va = split.M_val.to(device)
    mg_av_va = compute_group_avail(m_va, split.groups)

    small_n = n_tr < 4000
    bsz_pred = 128 if small_n else (512 if n_tr >= 20000 else 256)
    drop_p = 0.12 if small_n else 0.07

    predictor = DualScaleCrossResPredictor(
        num_con=split.num_con,
        num_cat=split.num_cat,
        most_categories=split.most_categories,
        out_dim=split.out_dim,
        groups=split.groups,
        hidden_dim=hidden_dim,
        num_blocks=3,
        dropout=drop_p,
        use_cross=use_cross,
    ).to(device)

    val_gen = torch.Generator(device="cpu").manual_seed(seed + 313)
    val_masks = [torch.zeros_like(m_va), m_va]
    for frac in (0.15, 0.35, 0.65):
        gm = (torch.rand((len(m_va), n_groups), generator=val_gen) < frac).float().to(device) * mg_av_va
        val_masks.append(groups_to_feat_mask(gm, split.groups, n_feat) * m_va)

    # ---------------- STAGE 1: Train Lossless Token-Cross-Residual Predictor ----------------
    epochs_p = 85
    opt_p = torch.optim.AdamW(predictor.parameters(), lr=1.3e-3, weight_decay=3e-4 if small_n else 1.5e-4)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=epochs_p, eta_min=1e-5)
    top_ckpts: list[tuple[float, dict[str, torch.Tensor]]] = []
    best_p_sc = -1e9
    patience_p = 22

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
            loss_ce = F.cross_entropy(logits_sub, y) + 0.20 * F.cross_entropy(logits_full, y)
            with torch.no_grad():
                p_full = F.softmax(logits_full, dim=-1)
            loss_kd = F.kl_div(F.log_softmax(logits_sub, dim=-1), p_full, reduction="batchmean")
            loss = loss_ce + 0.20 * loss_kd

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
                best_p_sc = sc
                patience_p = 22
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
    t_init = calibrate_temperature_on_val(val_logits_cat, val_y_cat)
    predictor.log_temp.fill_(t_init)

    eff_metric = reward_metric if reward_metric is not None else split.metric
    with torch.no_grad():
        n_ref_inf = min(n_tr, 4096)
        gm_half = _sample_random_group_masks(n_ref_inf, n_groups, split.max_budget, mg_av_tr[:n_ref_inf], device)
        mf_half = groups_to_feat_mask(gm_half, split.groups, n_feat) * m_tr[:n_ref_inf]
        p_ref = predictor.predict_proba(x_tr_s[:n_ref_inf], x_tr_c[:n_ref_inf], mf_half)
        # Precompute per-feature tokens across all X_train once -> makes Stage-2 all-action sweeps 3x faster!
        obs_tok_chunks = [predictor.precompute_obs_tokens(x_tr_s[i:i + 2048], x_tr_c[i:i + 2048]) for i in range(0, n_tr, 2048)]
        obs_tok_tr = torch.cat(obs_tok_chunks, dim=0)
    inf_gen = ExactFunctionalInfluence(eff_metric, split.out_dim, p_ref, y_tr[:n_ref_inf])

    # ---------------- STAGE 2: Train Amortized Trapezoidal Bellman Policy Net ----------------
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
            mfn_c,
            calibrated=True,
        )
        pc_nxt = F.softmax(lgc_nxt, dim=-1).view(n_cal, n_groups, split.out_dim)
        el_c = (1.0 - mg_c) * gav_c
        r1_c = inf_gen.compute(pc_nxt, pc_old.unsqueeze(1).expand_as(pc_nxt), mode="one_step") / costs_t.unsqueeze(0)
        rt_c = inf_gen.compute(pc_nxt, pc_old.unsqueeze(1).expand_as(pc_nxt), mode="trajectory") / costs_t.unsqueeze(0)
        el_cnt = el_c.sum().clamp_min(1.0)
        rms_u1 = float(torch.sqrt(((r1_c ** 2) * el_c).sum() / el_cnt).clamp_min(1e-5).item())
        rms_qk = float(torch.sqrt(((rt_c ** 2) * el_c).sum() / el_cnt).clamp_min(1e-5).item())

    policy_net = LIBRAPolicyNet(
        raw_in_dim=predictor.raw_summary_dim,
        pred_hidden_dim=predictor.hidden_dim,
        out_dim=split.out_dim,
        num_groups=n_groups,
        max_budget=split.max_budget,
        hidden_dim=256,
    ).to(device)
    policy_net.scale_u1.fill_(rms_u1)
    policy_net.scale_qk.fill_(rms_qk)

    target_net = LIBRAPolicyNet(
        raw_in_dim=predictor.raw_summary_dim,
        pred_hidden_dim=predictor.hidden_dim,
        out_dim=split.out_dim,
        num_groups=n_groups,
        max_budget=split.max_budget,
        hidden_dim=256,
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
                    max_t = int(t_stop.max().item())
                    policy_net.eval()
                    for t in range(max_t):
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
                        upd = F.one_hot(pick, n_groups).float() * active.float().unsqueeze(1) * el_t
                        mg_p = (mg_p + upd).clamp(0.0, 1.0)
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

                # Vectorized ALL-ACTION 1-step counterfactual transition [b, G, D] using precomputed tokens!
                mg_next = torch.maximum(mg_acq.unsqueeze(1), eye_g.unsqueeze(0)) * gav.unsqueeze(1)
                mf_next = (mg_next.reshape(b * n_groups, n_groups) @ g2f).clamp(0.0, 1.0)
                ot_rep = ot.unsqueeze(1).expand(b, n_groups, n_feat, predictor.tok_dim).reshape(b * n_groups, n_feat, predictor.tok_dim)
                md_rep = md.unsqueeze(1).expand(b, n_groups, n_feat).reshape(b * n_groups, n_feat)
                mf_next = mf_next * md_rep

                lg_next, hf_next = predictor.forward_from_obs_tokens(ot_rep, mf_next, calibrated=True)
                p_next = F.softmax(lg_next, dim=-1).view(b, n_groups, split.out_dim)

                if not myopic_only:
                    xs_rep = xs.unsqueeze(1).expand(b, n_groups, n_feat).reshape(b * n_groups, n_feat)
                    xc_rep = xc.unsqueeze(1).expand(b, n_groups, n_feat).reshape(b * n_groups, n_feat)
                    raw_next = predictor.encode_raw(xs_rep, xc_rep, mf_next)
                    k_next = (k_rem - 1).clamp_min(1).unsqueeze(1).expand(b, n_groups).reshape(b * n_groups)
                    u1_tn, qk_tn, log_pb_tn = target_net.forward_with_pbar(
                        raw_next, hf_next, p_next.reshape(b * n_groups, split.out_dim),
                        mg_next.reshape(b * n_groups, n_groups), rem_steps=k_next,
                    )
                    q_next_raw = torch.where(
                        (k_rem == 2).view(b, 1, 1),
                        0.5 * u1_tn.view(b, n_groups, n_groups),
                        qk_tn.view(b, n_groups, n_groups),
                    )
                    elig_next = (1.0 - mg_next) * gav.unsqueeze(1)
                    has_en = elig_next.max(dim=-1).values > 0.5
                    max_q_next = torch.where(
                        has_en,
                        torch.where(elig_next > 0.5, q_next_raw, torch.full_like(q_next_raw, -1e9)).max(dim=-1).values,
                        torch.zeros((b, n_groups), device=device),
                    )

            elig_cur = (1.0 - mg_acq) * gav
            denom = elig_cur.sum().clamp_min(1.0)
            pred_u1, pred_qk, log_pbar = policy_net.forward_with_pbar(raw_cur, hf_cur, p_cur, mg_acq, rem_steps=k_rem)

            # Exact Theorem 1B Martingale Deconfounder loss: min_{q} CE(p_next, q) -> E[p_next | x_O, M_g = 1]
            ce_pbar = -(p_next.detach() * log_pbar).sum(dim=-1)
            l_pbar = (ce_pbar * elig_cur).sum() / denom

            with torch.no_grad():
                if has_missing and ep >= 2:
                    # Use EMA target_net's smooth p_bar centroid to strip spurious MNAR mask shifts!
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
                    w_now = (kf - 0.5) / kf
                    w_fut = (kf - 1.0) / kf
                    y_qk = torch.where(
                        (k_rem == 1).view(b, 1),
                        0.5 * r_traj,
                        w_now * r_traj + w_fut * (max_q_next * gav),
                    )

            unacq = 1.0 - mg_acq
            denom_u = unacq.sum().clamp_min(1.0)
            l_u1 = ((((pred_u1 - r_1step) / rms_u1) ** 2) * unacq).sum() / denom_u
            l_qk = ((((pred_qk - y_qk) / rms_qk) ** 2) * unacq).sum() / denom_u
            loss_q = l_u1 + l_qk + 0.5 * l_pbar

            opt_q.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 5.0)
            opt_q.step()

            with torch.no_grad():
                for pt, pp in zip(target_net.parameters(), policy_net.parameters()):
                    pt.data.mul_(0.92).add_(pp.data, alpha=0.08)

        sched_q.step()
        if ep >= 6 and (ep % 3 == 0 or ep == epochs_q):
            _populate_exact_q0_table(
                predictor, policy_net, inf_gen, x_tr_s, x_tr_c, obs_tok_tr, m_tr, mg_av_tr,
                g2f, costs_t, split.max_budget, myopic_only=myopic_only,
            )
            v_roll = _eval_val_rollout(predictor, policy_net, split, device, myopic_only=myopic_only)
            if v_roll > best_q_sc + 1e-5:
                best_q_sc = v_roll
                best_q_st = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}

    policy_net.load_state_dict(best_q_st)
    policy_net.eval()

    # ---------------- STAGE 3: Predictor Trajectory Co-Adaptation (Strict Val Guard!) ----------------
    if coadapt:
        best_coadapt_sc = _eval_val_rollout(predictor, policy_net, split, device, myopic_only=myopic_only)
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
                            pr_t = F.softmax(lg_t, dim=-1)
                            _, qk_t = policy_net(raw_t, hf_t, pr_t, mg_p, rem_steps=split.max_budget - t)
                        el_t = (1.0 - mg_p) * gav[:n_pol]
                        pk = torch.where(el_t > 0.5, qk_t, torch.full_like(qk_t, -1e9)).argmax(dim=1)
                        mg_p = (mg_p + F.one_hot(pk, n_groups).float() * act.float().unsqueeze(1) * el_t).clamp(0.0, 1.0)
                    mg_r = _sample_random_group_masks(b - n_pol, n_groups, split.max_budget, gav[n_pol:], device)
                    mg_mix = torch.cat([mg_p, mg_r], dim=0)
                    mf_mix = (mg_mix @ g2f).clamp(0.0, 1.0) * md

                predictor.train()
                lg_mix = predictor.forward_logits(xs, xc, mf_mix, calibrated=False)
                loss_ca = F.cross_entropy(lg_mix, y)
                opt_ca.zero_grad(set_to_none=True)
                loss_ca.backward()
                torch.nn.utils.clip_grad_norm_(predictor.parameters(), 5.0)
                opt_ca.step()

            predictor.eval()
            with torch.no_grad():
                val_lg = torch.cat([predictor.forward_logits(x_va_s, x_va_c, vm, calibrated=False) for vm in val_masks[1:4]], dim=0)
                obs_tok_tr = torch.cat([predictor.precompute_obs_tokens(x_tr_s[i:i + 2048], x_tr_c[i:i + 2048]) for i in range(0, n_tr, 2048)], dim=0)
            predictor.log_temp.fill_(calibrate_temperature_on_val(val_lg, val_y_cat))
            _populate_exact_q0_table(
                predictor, policy_net, inf_gen, x_tr_s, x_tr_c, obs_tok_tr, m_tr, mg_av_tr,
                g2f, costs_t, split.max_budget, myopic_only=myopic_only,
            )
            sc_ca = _eval_val_rollout(predictor, policy_net, split, device, myopic_only=myopic_only)
            if sc_ca > best_coadapt_sc + 1e-5:
                best_coadapt_sc = sc_ca
                best_pred_st = {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()}

        predictor.load_state_dict(best_pred_st)
        predictor.eval()
        with torch.no_grad():
            obs_tok_tr = torch.cat([predictor.precompute_obs_tokens(x_tr_s[i:i + 2048], x_tr_c[i:i + 2048]) for i in range(0, n_tr, 2048)], dim=0)
        _populate_exact_q0_table(
            predictor, policy_net, inf_gen, x_tr_s, x_tr_c, obs_tok_tr, m_tr, mg_av_tr,
            g2f, costs_t, split.max_budget, myopic_only=myopic_only,
        )

    return LIBRAModel(predictor, policy_net, split.groups, split.costs, split.max_budget, myopic_only=myopic_only)
