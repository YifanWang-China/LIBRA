"""Clinical Same-Predictor Decoupling Policies & Transfer Wrappers (Experiment 107).

Provides:
  1. `FrozenStrongPredictor`: Stage-1 ONLY `DualScaleCrossResPredictor` (no Stage-3 co-adapt),
     frozen completely (`requires_grad_(False)`, `eval()`).
  2. ALL 7 competing policies operating on the EXACT SAME frozen strong predictor:
       - Random_SameStrong
       - Routine_BloodGas_SameStrong
       - Routine_ChemRenal_SameStrong
       - GreedyStatic_SameStrong
       - DIME_Policy_SameStrong       (ICLR 2024 value network on frozen strong predictor)
       - AACO_kNN_SameStrong          (ICML 2024 k-NN counterfactual CMI on frozen strong predictor)
       - LIBRA_Policy_SameStrong      (Scale-aligned Theorem 1A/1B/2/3 on frozen strong predictor)
  3. Track 2 (`SameFixedMLP`): 5 competing policies operating on the EXACT SAME frozen FixedMLP:
       - Random_SameFixed
       - Routine_BloodGas_SameFixed
       - GreedyStatic_SameFixed
       - AACO_kNN_SameFixed
       - LIBRA_Policy_SameFixed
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
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP100_DIR = ROOT / "experiments" / "100_scope_public_benchmarks"
EXP105_DIR = ROOT / "experiments" / "105_libra_public_blind_benchmarks"
EXP106_DIR = ROOT / "experiments" / "106_libra_tricohort_nmi"
SEFA_REPO = ROOT.parent / "cost_aware_reference_code" / "sefa_3af8da2c"

for _p in (str(EXP100_DIR), str(EXP105_DIR), str(EXP106_DIR), str(SEFA_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines100 import OfficialBaselinePolicy, SamePredictorCounterfactualPolicy  # noqa: E402
from datasets100 import BenchmarkSplit  # noqa: E402
from libra105 import DualScaleCrossResPredictor, ExactFunctionalInfluence, LIBRAPolicyNet  # noqa: E402
from models.constants import log_eps  # noqa: E402
from models.fixed_mlp import FixedMLP  # noqa: E402
from models106 import (  # noqa: E402
    ClinicalLIBRAModel,
    PostHocTemperatureCalibrator,
    panel_mask_to_feat_mask,
    sample_clinical_panel_masks,
)


def fit_stage1_strong_predictor(split, seed: int, device: torch.device) -> DualScaleCrossResPredictor:
    """Train ONLY Stage-1 Lossless DualScaleCrossResPredictor (zero policy feedback) and freeze it."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Works transparently for BOTH ClinicalCohortSplit and CrossSystemTransferSplit!
    x_tr_s = (split.X_src_train_std if hasattr(split, "X_src_train_std") else split.X_train_std).to(device)
    x_tr_c = (split.X_src_train_cdf if hasattr(split, "X_src_train_cdf") else split.X_train_cdf).to(device)
    y_tr = (split.y_src_train if hasattr(split, "y_src_train") else split.y_train).to(device)
    m_tr = (split.M_src_train if hasattr(split, "M_src_train") else split.M_train).to(device)
    pav_tr = (split.P_avail_src_train if hasattr(split, "P_avail_src_train") else split.P_avail_train).to(device)

    x_va_s = (split.X_src_val_std if hasattr(split, "X_src_val_std") else split.X_val_std).to(device)
    x_va_c = (split.X_src_val_cdf if hasattr(split, "X_src_val_cdf") else split.X_val_cdf).to(device)
    y_va_np = (split.y_src_val if hasattr(split, "y_src_val") else split.y_val).cpu().numpy()
    m_va = (split.M_src_val if hasattr(split, "M_src_val") else split.M_val).to(device)
    pav_va = (split.P_avail_src_val if hasattr(split, "P_avail_src_val") else split.P_avail_val).to(device)

    n_tr, n_feat = x_tr_s.shape
    small_n = n_tr < 5000
    bsz_pred = 128 if small_n else 384
    drop_p = 0.14 if small_n else 0.09
    all_groups = (tuple(range(split.num_free)),) + split.panel_groups

    predictor = DualScaleCrossResPredictor(
        num_con=n_feat, num_cat=0, most_categories=0, out_dim=2,
        groups=all_groups, tok_dim=10, enc_hidden=28, hidden_dim=256,
        num_blocks=3, dropout=drop_p, use_cross=True,
    ).to(device)

    val_gen = torch.Generator(device="cpu").manual_seed(seed + 515)
    val_pms = [
        torch.zeros_like(pav_va),
        pav_va,
        ((torch.rand(pav_va.shape, generator=val_gen) < 0.30).float().to(device) * pav_va),
        ((torch.rand(pav_va.shape, generator=val_gen) < 0.65).float().to(device) * pav_va),
    ]
    val_mfs = [panel_mask_to_feat_mask(pm, m_va, split.num_free, split.panel_groups) for pm in val_pms]

    epochs_p = 55 if n_tr > 20000 else 70
    opt_p = torch.optim.AdamW(predictor.parameters(), lr=1.1e-3, weight_decay=3e-4 if small_n else 1.5e-4)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=epochs_p, eta_min=1e-5)
    top_ckpts: list[tuple[float, dict[str, torch.Tensor]]] = []
    best_p_sc, patience = -1e9, 16

    for ep in range(1, epochs_p + 1):
        predictor.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz_pred):
            idx = perm[s:s + bsz_pred]
            if len(idx) < 4:
                continue
            xs, xc, y, md, pav = x_tr_s[idx], x_tr_c[idx], y_tr[idx], m_tr[idx], pav_tr[idx]
            mf_sub = panel_mask_to_feat_mask(sample_clinical_panel_masks(pav, device), md, split.num_free, split.panel_groups)
            mf_full = panel_mask_to_feat_mask(pav, md, split.num_free, split.panel_groups)
            obs_tok = predictor.precompute_obs_tokens(xs, xc)
            lg_sub, _ = predictor.forward_from_obs_tokens(obs_tok, mf_sub, calibrated=False)
            lg_full, _ = predictor.forward_from_obs_tokens(obs_tok, mf_full, calibrated=False)
            with torch.no_grad():
                p_full = F.softmax(lg_full, dim=-1)
            loss = (
                F.cross_entropy(lg_sub, y)
                + 0.20 * F.cross_entropy(lg_full, y)
                + 0.20 * F.kl_div(F.log_softmax(lg_sub, dim=-1), p_full, reduction="batchmean")
            )
            opt_p.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 5.0)
            opt_p.step()
        sched_p.step()

        if ep % 2 == 0 or ep == epochs_p:
            predictor.eval()
            with torch.no_grad():
                scs = []
                for vmf in val_mfs:
                    pv = predictor.predict_proba(x_va_s, x_va_c, vmf)[:, 1].cpu().numpy()
                    scs.append(0.5 * roc_auc_score(y_va_np, pv) + 0.5 * average_precision_score(y_va_np, pv))
                sc = float(np.mean(scs))
            snap = {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()}
            top_ckpts.append((sc, snap))
            top_ckpts.sort(key=lambda it: it[0], reverse=True)
            top_ckpts = top_ckpts[:3]
            if sc > best_p_sc + 1e-5:
                best_p_sc, patience = sc, 16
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
    for p in predictor.parameters():
        p.requires_grad_(False)
    return predictor


def _extract_src_tensors(split, device: torch.device):
    xs_tr = (split.X_src_train_std if hasattr(split, "X_src_train_std") else split.X_train_std).to(device)
    xc_tr = (split.X_src_train_cdf if hasattr(split, "X_src_train_cdf") else split.X_train_cdf).to(device)
    y_tr = (split.y_src_train if hasattr(split, "y_src_train") else split.y_train).to(device)
    md_tr = (split.M_src_train if hasattr(split, "M_src_train") else split.M_train).to(device)
    pav_tr = (split.P_avail_src_train if hasattr(split, "P_avail_src_train") else split.P_avail_train).to(device)

    xs_va = (split.X_src_val_std if hasattr(split, "X_src_val_std") else split.X_val_std).to(device)
    xc_va = (split.X_src_val_cdf if hasattr(split, "X_src_val_cdf") else split.X_val_cdf).to(device)
    y_va = (split.y_src_val if hasattr(split, "y_src_val") else split.y_val)
    md_va = (split.M_src_val if hasattr(split, "M_src_val") else split.M_val).to(device)
    pav_va = (split.P_avail_src_val if hasattr(split, "P_avail_src_val") else split.P_avail_val).to(device)
    return xs_tr, xc_tr, y_tr, md_tr, pav_tr, xs_va, xc_va, y_va, md_va, pav_va


def compute_greedy_static_panel_order(predictor_fn, xs_tr, xc_tr, md_tr, pav_tr, y_tr_np, split) -> torch.Tensor:
    """Sequential greedy cost-efficiency panel ranking strictly on X_train."""
    n_sub = min(len(xs_tr), 6000)
    n_pan = len(split.panel_groups)
    device = xs_tr.device
    rem = list(range(n_pan))
    chosen: list[int] = []
    xs_s, xc_s, md_s, pav_s, ys = xs_tr[:n_sub], xc_tr[:n_sub], md_tr[:n_sub], pav_tr[:n_sub], y_tr_np[:n_sub]

    with torch.no_grad():
        pm_cur = torch.zeros((n_sub, n_pan), device=device)
        mf_cur = panel_mask_to_feat_mask(pm_cur, md_s, split.num_free, split.panel_groups)
        p_cur = predictor_fn(xs_s, xc_s, mf_cur)
        base_u = 0.5 * roc_auc_score(ys, p_cur) + 0.5 * average_precision_score(ys, p_cur)
        for _ in range(n_pan):
            if len(rem) <= 1:
                break
            best_g, best_rate = rem[0], -1e9
            for pi in rem:
                pm_cand = pm_cur.clone()
                pm_cand[:, pi] = 1.0
                mf_cand = panel_mask_to_feat_mask(pm_cand * pav_s, md_s, split.num_free, split.panel_groups)
                p_cand = predictor_fn(xs_s, xc_s, mf_cand)
                u_cand = 0.5 * roc_auc_score(ys, p_cand) + 0.5 * average_precision_score(ys, p_cand)
                rate = (u_cand - base_u) / float(split.panel_costs[pi])
                if rate > best_rate:
                    best_rate, best_g, best_u = rate, pi, u_cand
            chosen.append(best_g)
            rem.remove(best_g)
            pm_cur[:, best_g] = 1.0
            base_u = best_u
    chosen.extend(rem)
    scores = torch.zeros(n_pan, dtype=torch.float32, device=device)
    for rk, pi in enumerate(chosen):
        scores[pi] = float(n_pan - rk)
    return scores


class DIMEValueNetSamePred(nn.Module):
    """Discriminative CMI value network (ICLR 2024 DIME objective) on ANY frozen predictor."""

    def __init__(self, in_dim: int, num_panels: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_panels),
            nn.Softplus(),
        )

    def forward(self, raw_enc: torch.Tensor, hf: torch.Tensor, probs: torch.Tensor, paq: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([raw_enc, hf, probs, paq], dim=-1))


def fit_dime_policy_same_strong(
    predictor: DualScaleCrossResPredictor,
    split,
    seed: int,
    device: torch.device,
) -> DIMEValueNetSamePred:
    """Train DIME CMI value network strictly on the frozen strong predictor with val B=1.00 early stopping."""
    torch.manual_seed(seed + 303)
    xs_tr, xc_tr, y_tr, md_tr, pav_tr, xs_va, xc_va, y_va, md_va, pav_va = _extract_src_tensors(split, device)
    n_tr, n_feat = xs_tr.shape
    n_pan = len(split.panel_groups)
    costs_t = torch.tensor(split.panel_costs, dtype=torch.float32, device=device).unsqueeze(0)
    y_va_np = y_va.cpu().numpy()

    in_dim = predictor.raw_summary_dim + predictor.hidden_dim + 2 + n_pan
    vnet = DIMEValueNetSamePred(in_dim, n_pan, hidden_dim=256).to(device)
    opt = torch.optim.AdamW(vnet.parameters(), lr=8e-4, weight_decay=1e-4)

    p2f = torch.zeros((n_pan, n_feat), device=device)
    for pi, cols in enumerate(split.panel_groups):
        p2f[pi, cols] = 1.0
    free_1d = torch.zeros((1, n_feat), device=device)
    free_1d[0, :split.num_free] = 1.0

    def pm_to_mf(pm: torch.Tensor, md: torch.Tensor) -> torch.Tensor:
        return (free_1d + (pm @ p2f)).clamp(0.0, 1.0) * md

    @torch.no_grad()
    def eval_val_b100() -> float:
        vnet.eval()
        n_v = len(xs_va)
        pm_v = torch.zeros((n_v, n_pan), device=device)
        cap_tot = 1.00 * n_v
        spent = 0.0
        for st_cap in (0.55 * cap_tot, cap_tot):
            sc_list = []
            for s in range(0, n_v, 2048):
                e = min(s + 2048, n_v)
                mf = pm_to_mf(pm_v[s:e], md_va[s:e])
                raw = predictor.encode_raw(xs_va[s:e], xc_va[s:e], mf)
                lg, hf = predictor.forward_logits_and_feat(xs_va[s:e], xc_va[s:e], mf, calibrated=True)
                pr = F.softmax(lg, dim=-1)
                hp = -torch.sum(pr * torch.log(pr + log_eps), dim=-1, keepdim=True)
                cmi = hp * vnet(raw, hf, pr, pm_v[s:e]) / costs_t
                el = (1.0 - pm_v[s:e]) * pav_va[s:e]
                sc_list.append(torch.where(el > 0.5, cmi, torch.full_like(cmi, -1e9)))
            s_pan = torch.cat(sc_list, dim=0)
            bsc, bg = s_pan.max(dim=1)
            sc_np, g_np, pm_np = bsc.cpu().numpy(), bg.cpu().numpy(), pm_v.cpu().numpy()
            for ri in np.argsort(-sc_np):
                if sc_np[ri] < -1e8:
                    break
                g = int(g_np[ri])
                c = float(split.panel_costs[g])
                if spent + c <= st_cap + 1e-6:
                    pm_np[ri, g] = 1.0
                    spent += c
                if spent > st_cap - 0.999:
                    break
            pm_v = torch.from_numpy(pm_np).to(device)
        pv = predictor.predict_proba(xs_va, xc_va, pm_to_mf(pm_v, md_va))[:, 1].cpu().numpy()
        return float(0.5 * roc_auc_score(y_va_np, pv) + 0.5 * average_precision_score(y_va_np, pv))

    with torch.no_grad():
        obs_tok_tr = torch.cat([predictor.precompute_obs_tokens(xs_tr[i:i + 2048], xc_tr[i:i + 2048]) for i in range(0, n_tr, 2048)], dim=0)

    bsz = 256
    steps_per_ep = min(90, max(30, n_tr // bsz))
    best_sc, best_st = -1e9, {k: v.detach().cpu().clone() for k, v in vnet.state_dict().items()}

    eps_sched = np.linspace(0.40, 0.05, 16)
    for ep, eps in enumerate(eps_sched, start=1):
        vnet.train()
        for _ in range(steps_per_ep):
            idx = torch.randint(0, n_tr, (bsz,), device=device)
            xs, xc, ot, y, md, pav = xs_tr[idx], xc_tr[idx], obs_tok_tr[idx], y_tr[idx], md_tr[idx], pav_tr[idx]
            pm_acq = torch.zeros((len(xs), n_pan), device=device)
            mf_acq = pm_to_mf(pm_acq, md)
            with torch.no_grad():
                lg_prev, hf_prev = predictor.forward_from_obs_tokens(ot, mf_acq, calibrated=True)
                l_prev = F.cross_entropy(lg_prev, y, reduction="none")
                p_prev = F.softmax(lg_prev, dim=-1)

            opt.zero_grad(set_to_none=True)
            tot_loss = torch.tensor(0.0, device=device)
            for _ in range(min(3, n_pan)):
                with torch.no_grad():
                    raw_p = predictor.encode_raw(xs, xc, mf_acq)
                    hp = -torch.sum(p_prev * torch.log(p_prev + log_eps), dim=-1, keepdim=True)
                el = (1.0 - pm_acq) * pav
                cmi_raw = vnet(raw_p, hf_prev, p_prev, pm_acq) * hp
                with torch.no_grad():
                    cmi_g = cmi_raw.detach() / costs_t
                    c_max = F.one_hot((cmi_g * el + (1.0 - pm_acq) * 1e-6).argmax(dim=-1), n_pan).float()
                    unif = F.one_hot((torch.rand_like(cmi_g) * el + (1.0 - pm_acq) * 1e-6).argmax(dim=-1), n_pan).float()
                    ch_g = torch.bernoulli(torch.full((len(xs), 1), float(1.0 - eps), device=device))
                    g_up = (ch_g * c_max + (1.0 - ch_g) * unif) * el
                    pm_acq = torch.max(pm_acq, g_up)
                    mf_acq = pm_to_mf(pm_acq, md)
                    lg_nxt, hf_nxt = predictor.forward_from_obs_tokens(ot, mf_acq, calibrated=True)
                    l_nxt = F.cross_entropy(lg_nxt, y, reduction="none")
                    delta = l_prev - l_nxt
                    p_nxt = F.softmax(lg_nxt, dim=-1)
                cmi_pred = (cmi_raw * g_up).sum(dim=-1)
                tot_loss = tot_loss + (((cmi_pred - delta) ** 2) * g_up.sum(dim=-1)).sum() / g_up.sum().clamp_min(1.0)
                l_prev, p_prev, hf_prev = l_nxt, p_nxt, hf_nxt
            tot_loss.backward()
            torch.nn.utils.clip_grad_norm_(vnet.parameters(), 5.0)
            opt.step()

        if ep % 2 == 0 or ep == len(eps_sched):
            sc = eval_val_b100()
            if sc > best_sc + 1e-5:
                best_sc = sc
                best_st = {k: v.detach().cpu().clone() for k, v in vnet.state_dict().items()}

    vnet.load_state_dict(best_st)
    vnet.eval()
    return vnet


class AACOCounterfactualSameStrong:
    """Fast GPU ICML 2024 AACO k-NN counterfactual acquisition operating directly on frozen DualScaleCrossResPredictor."""

    def __init__(self, predictor: DualScaleCrossResPredictor, split, seed: int = 0, max_ref: int = 4096, k_neighbors: int = 20):
        self.predictor = predictor.eval()
        self.split = split
        self.device = next(predictor.parameters()).device
        self.num_free = split.num_free
        self.panel_groups = split.panel_groups
        self.num_pan = len(split.panel_groups)
        self.costs = torch.tensor(split.panel_costs, dtype=torch.float32, device=self.device)
        self.k_neighbors = k_neighbors

        xs_tr = (split.X_src_train_std if hasattr(split, "X_src_train_std") else split.X_train_std)
        xc_tr = (split.X_src_train_cdf if hasattr(split, "X_src_train_cdf") else split.X_train_cdf)
        md_tr = (split.M_src_train if hasattr(split, "M_src_train") else split.M_train)
        pav_tr = (split.P_avail_src_train if hasattr(split, "P_avail_src_train") else split.P_avail_train)

        rng = np.random.default_rng(seed + 888)
        n_ref = min(len(xs_tr), max_ref)
        idx = torch.from_numpy(rng.choice(len(xs_tr), size=n_ref, replace=False)).long()
        self.X_ref = xs_tr[idx].to(self.device)
        self.M_ref = md_tr[idx].to(self.device)
        self.P_avail_ref = pav_tr[idx].to(self.device)
        with torch.no_grad():
            self.tok_ref = self.predictor.precompute_obs_tokens(self.X_ref, xc_tr[idx].to(self.device))
            # Precompute weighted squared ref features for fast batched masked k-NN
            self.r2 = (self.X_ref ** 2) * self.M_ref
            self.rm = self.X_ref * self.M_ref

    @torch.no_grad()
    def score_panels(self, xs: torch.Tensor, xc: torch.Tensor, m_data: torch.Tensor, pm_acq: torch.Tensor, pm_avail: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
        n_rows, n_feat = xs.shape
        n_pan, k = self.num_pan, self.k_neighbors
        out_s = torch.empty((n_rows, n_pan), device=self.device)
        mf_cur_all = panel_mask_to_feat_mask(pm_acq, m_data, self.num_free, self.panel_groups)
        # Uniform observed Euclidean distance matching ICML'24 AACO over jointly observed entries
        r_m_T = self.M_ref.T
        r2_T = self.r2.T
        rm_T = self.rm.T

        for s in range(0, n_rows, chunk_size):
            e = min(s + chunk_size, n_rows)
            b = e - s
            xb, xcb, mfb = xs[s:e], xc[s:e], mf_cur_all[s:e]
            xb_m = xb * mfb
            # Jointly observed sum-squared diff normalized by count of jointly observed features
            joint_cnt = (mfb @ r_m_T).clamp_min(1.0)
            dist2 = ((xb_m ** 2) @ r_m_T + mfb @ r2_T - 2.0 * (xb_m @ rm_T)).clamp_min(0.0) / joint_cnt
            _, knn_idx = dist2.topk(k, dim=1, largest=False)  # [b, k]

            ot_q = self.predictor.precompute_obs_tokens(xb, xcb)  # [b, D, tok]
            ot_cand = ot_q[:, None, None, :, :].expand(b, k, n_pan, n_feat, self.predictor.tok_dim).clone()
            mf_cand = mfb[:, None, None, :].expand(b, k, n_pan, n_feat).clone()
            tok_knn = self.tok_ref[knn_idx]  # [b, k, D, tok]
            m_knn = self.M_ref[knn_idx]      # [b, k, D]

            for pi, cols in enumerate(self.panel_groups):
                ot_cand[:, :, pi, cols, :] = tok_knn[:, :, cols, :]
                mf_cand[:, :, pi, cols] = m_knn[:, :, cols]

            lg = self.predictor.forward_from_obs_tokens(
                ot_cand.reshape(b * k * n_pan, n_feat, self.predictor.tok_dim),
                mf_cand.reshape(b * k * n_pan, n_feat),
                calibrated=True,
            )[0]
            pr = F.softmax(lg, dim=-1).view(b, k, n_pan, 2)
            # Only aggregate neighbors where panel was available in M_ref!
            pav_k = self.P_avail_ref[knn_idx]  # [b, k, P]
            cnt_p = pav_k.sum(dim=1, keepdim=True).clamp_min(1.0)
            w_norm = (pav_k / cnt_p).unsqueeze(-1)
            p_bar = (w_norm * pr).sum(dim=1, keepdim=True)
            kl = (pr * (torch.log(pr.clamp_min(1e-12)) - torch.log(p_bar.clamp_min(1e-12)))).sum(dim=-1)
            v1 = (kl * (pav_k / cnt_p)).sum(dim=1) / self.costs.unsqueeze(0)
            el = (1.0 - pm_acq[s:e]) * pm_avail[s:e]
            out_s[s:e] = torch.where(el > 0.5, v1, torch.full_like(v1, -1e9))

        return out_s


def fit_libra_policy_on_frozen_predictor(
    predictor: DualScaleCrossResPredictor,
    split,
    seed: int,
    device: torch.device,
    deconfound: bool = True,
) -> ClinicalLIBRAModel:
    """Train ONLY Stage-2 Scale-Aligned LIBRA PolicyNet on the exact frozen Stage-1 predictor."""
    torch.manual_seed(seed + 707)
    np.random.seed(seed + 707)
    xs_tr, xc_tr, y_tr, m_tr, pav_tr, xs_va, xc_va, y_va, m_va, pav_va = _extract_src_tensors(split, device)
    n_tr, n_feat = xs_tr.shape
    n_pan = len(split.panel_groups)
    y_va_np = y_va.cpu().numpy()

    with torch.no_grad():
        obs_tok_tr = torch.cat([predictor.precompute_obs_tokens(xs_tr[i:i + 2048], xc_tr[i:i + 2048]) for i in range(0, n_tr, 2048)], dim=0)
        n_ref = min(n_tr, 4096)
        pm_r = sample_clinical_panel_masks(pav_tr[:n_ref], device)
        mf_r = panel_mask_to_feat_mask(pm_r, m_tr[:n_ref], split.num_free, split.panel_groups)
        p_ref = predictor.predict_proba(xs_tr[:n_ref], xc_tr[:n_ref], mf_r)
    inf_gen = ExactFunctionalInfluence("auroc_auprc", 2, p_ref, y_tr[:n_ref])

    costs_t = torch.tensor(split.panel_costs, dtype=torch.float32, device=device)
    eye_p = torch.eye(n_pan, device=device)
    p2f = torch.zeros((n_pan, n_feat), device=device)
    for pi, cols in enumerate(split.panel_groups):
        p2f[pi, cols] = 1.0
    free_mask_1d = torch.zeros((1, n_feat), device=device)
    free_mask_1d[0, :split.num_free] = 1.0

    def pm_to_mf_fast(pm: torch.Tensor, md: torch.Tensor) -> torch.Tensor:
        return (free_mask_1d + (pm @ p2f)).clamp(0.0, 1.0) * md

    with torch.no_grad():
        n_cal = min(n_tr, 512)
        ot_c, md_c, pav_c = obs_tok_tr[:n_cal], m_tr[:n_cal], pav_tr[:n_cal]
        pm_c = sample_clinical_panel_masks(pav_c, device)
        mf_c = pm_to_mf_fast(pm_c, md_c)
        lg_o, _ = predictor.forward_from_obs_tokens(ot_c, mf_c, calibrated=True)
        pc_o = F.softmax(lg_o, dim=-1)
        pmn_c = torch.maximum(pm_c.unsqueeze(1), eye_p.unsqueeze(0)) * pav_c.unsqueeze(1)
        mfn_c = pm_to_mf_fast(pmn_c.reshape(n_cal * n_pan, n_pan), md_c.unsqueeze(1).expand(n_cal, n_pan, n_feat).reshape(n_cal * n_pan, n_feat))
        lg_n, _ = predictor.forward_from_obs_tokens(
            ot_c.unsqueeze(1).expand(n_cal, n_pan, n_feat, predictor.tok_dim).reshape(n_cal * n_pan, n_feat, predictor.tok_dim),
            mfn_c, calibrated=True,
        )
        pc_n = F.softmax(lg_n, dim=-1).view(n_cal, n_pan, 2)
        el_c = (1.0 - pm_c) * pav_c
        r1_c = inf_gen.compute(pc_n, pc_o.unsqueeze(1).expand_as(pc_n), mode="one_step") / costs_t.unsqueeze(0)
        rt_c = inf_gen.compute(pc_n, pc_o.unsqueeze(1).expand_as(pc_n), mode="trajectory") / costs_t.unsqueeze(0)
        cnt_c = el_c.sum().clamp_min(1.0)
        rms_u1 = float(torch.sqrt(((r1_c ** 2) * el_c).sum() / cnt_c).clamp_min(1e-5).item())
        rms_qk = float(torch.sqrt(((rt_c ** 2) * el_c).sum() / cnt_c).clamp_min(1e-5).item())

    policy_net = LIBRAPolicyNet(
        raw_in_dim=predictor.raw_summary_dim, pred_hidden_dim=predictor.hidden_dim,
        out_dim=2, num_groups=n_pan, max_budget=n_pan, hidden_dim=256,
    ).to(device)
    policy_net.scale_u1.fill_(rms_u1)
    policy_net.scale_qk.fill_(rms_qk)

    target_net = LIBRAPolicyNet(
        raw_in_dim=predictor.raw_summary_dim, pred_hidden_dim=predictor.hidden_dim,
        out_dim=2, num_groups=n_pan, max_budget=n_pan, hidden_dim=256,
    ).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    bsz_pol = 256
    epochs_q = 30
    steps_per_ep = min(90, max(30, n_tr // bsz_pol))
    opt_q = torch.optim.AdamW(policy_net.parameters(), lr=1.4e-3, weight_decay=1e-4)
    sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=epochs_q, eta_min=2e-5)

    @torch.no_grad()
    def eval_val_b100() -> float:
        agent = ClinicalLIBRAModel(predictor, policy_net, split, myopic_only=False)
        n_v = len(xs_va)
        pm_v = torch.zeros((n_v, n_pan), device=device)
        cap_tot = 1.00 * n_v
        spent = 0.0
        for st_cap, rem_k in ((0.55 * cap_tot, 2), (cap_tot, 1)):
            s_pan = agent.score_panels(xs_va, xc_va, m_va, pm_v, pav_va, rem_steps=rem_k)
            bsc, bg = s_pan.max(dim=1)
            sc_np, g_np, pm_np = bsc.cpu().numpy(), bg.cpu().numpy(), pm_v.cpu().numpy()
            for ri in np.argsort(-sc_np):
                if sc_np[ri] < -1e8:
                    break
                g = int(g_np[ri])
                c = float(split.panel_costs[g])
                if spent + c <= st_cap + 1e-6:
                    pm_np[ri, g] = 1.0
                    spent += c
                if spent > st_cap - 0.999:
                    break
            pm_v = torch.from_numpy(pm_np).to(device)
        pv = agent.predict_proba_panels(xs_va, xc_va, m_va, pm_v)[:, 1].cpu().numpy()
        return float(0.5 * roc_auc_score(y_va_np, pv) + 0.5 * average_precision_score(y_va_np, pv))

    best_q_sc, best_q_st = -1e9, {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}

    for ep in range(1, epochs_q + 1):
        policy_net.train()
        for _ in range(steps_per_ep):
            idx = torch.randint(0, n_tr, (bsz_pol,), device=device)
            xs, xc, ot, md, pav = xs_tr[idx], xc_tr[idx], obs_tok_tr[idx], m_tr[idx], pav_tr[idx]
            b = len(idx)

            with torch.no_grad():
                n_z = b // 2
                pm_acq = torch.cat([torch.zeros((n_z, n_pan), device=device), sample_clinical_panel_masks(pav[n_z:], device)], dim=0)
                k_rem = torch.randint(1, min(3, n_pan) + 1, (b,), device=device)
                k_rem[:n_z // 2] = 1
                k_rem[n_z // 2:n_z] = min(2, n_pan)

                mf_cur = pm_to_mf_fast(pm_acq, md)
                raw_cur = predictor.encode_raw(xs, xc, mf_cur)
                lg_cur, hf_cur = predictor.forward_from_obs_tokens(ot, mf_cur, calibrated=True)
                p_cur = F.softmax(lg_cur, dim=-1)

                pm_next = torch.maximum(pm_acq.unsqueeze(1), eye_p.unsqueeze(0)) * pav.unsqueeze(1)
                mf_next = pm_to_mf_fast(pm_next.reshape(b * n_pan, n_pan), md.unsqueeze(1).expand(b, n_pan, n_feat).reshape(b * n_pan, n_feat))
                ot_rep = ot.unsqueeze(1).expand(b, n_pan, n_feat, predictor.tok_dim).reshape(b * n_pan, n_feat, predictor.tok_dim)
                lg_next, hf_next = predictor.forward_from_obs_tokens(ot_rep, mf_next, calibrated=True)
                p_next = F.softmax(lg_next, dim=-1).view(b, n_pan, 2)

                xs_rep = xs.unsqueeze(1).expand(b, n_pan, n_feat).reshape(b * n_pan, n_feat)
                xc_rep = xc.unsqueeze(1).expand(b, n_pan, n_feat).reshape(b * n_pan, n_feat)
                raw_next = predictor.encode_raw(xs_rep, xc_rep, mf_next)
                k_next = (k_rem - 1).clamp_min(1).unsqueeze(1).expand(b, n_pan).reshape(b * n_pan)
                # Fixed k_rem == 2 scale alignment: bootstrap directly from qk_tn!
                _, qk_tn = target_net(raw_next, hf_next, p_next.reshape(b * n_pan, 2), pm_next.reshape(b * n_pan, n_pan), rem_steps=k_next)
                q_nr = qk_tn.view(b, n_pan, n_pan)
                el_n = (1.0 - pm_next) * pav.unsqueeze(1)
                he_n = el_n.max(dim=-1).values > 0.5
                mx_qn = torch.where(he_n, torch.where(el_n > 0.5, q_nr, torch.full_like(q_nr, -1e9)).max(dim=-1).values, torch.zeros((b, n_pan), device=device))

            elig_cur = (1.0 - pm_acq) * pav
            denom = elig_cur.sum().clamp_min(1.0)
            pred_u1, pred_qk, log_pbar = policy_net.forward_with_pbar(raw_cur, hf_cur, p_cur, pm_acq, rem_steps=k_rem)
            l_pbar = (-(p_next.detach() * log_pbar).sum(dim=-1) * elig_cur).sum() / denom

            with torch.no_grad():
                if deconfound and ep >= 2:
                    _, _, log_pb_ref = target_net.forward_with_pbar(raw_cur, hf_cur, p_cur, pm_acq, rem_steps=k_rem)
                    p_base = log_pb_ref.exp()
                else:
                    p_base = p_cur.unsqueeze(1).expand_as(p_next)
                r_1step = inf_gen.compute(p_next, p_base, mode="one_step") / costs_t.unsqueeze(0)
                r_traj = inf_gen.compute(p_next, p_base, mode="trajectory") / costs_t.unsqueeze(0)
                kf = k_rem.float().unsqueeze(1)
                y_qk = torch.where((k_rem == 1).view(b, 1), 0.5 * r_traj, ((kf - 0.5) / kf) * r_traj + ((kf - 1.0) / kf) * mx_qn)

            loss_q = ((((pred_u1 - r_1step) / rms_u1) ** 2) * elig_cur).sum() / denom + ((((pred_qk - y_qk) / rms_qk) ** 2) * elig_cur).sum() / denom + 0.5 * l_pbar
            opt_q.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 5.0)
            opt_q.step()
            with torch.no_grad():
                for pt, pp in zip(target_net.parameters(), policy_net.parameters()):
                    pt.data.mul_(0.92).add_(pp.data, alpha=0.08)

        sched_q.step()
        if ep >= 4 and (ep % 3 == 0 or ep == epochs_q):
            policy_net.eval()
            v_sc = eval_val_b100()
            if v_sc > best_q_sc + 1e-5:
                best_q_sc = v_sc
                best_q_st = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}

    policy_net.load_state_dict(best_q_st)
    policy_net.eval()
    return ClinicalLIBRAModel(predictor, policy_net, split, myopic_only=False)


# ==============================================================================
# Track 2: Frozen FixedMLP + SameFixed Acquisition Policies
# ==============================================================================
def fit_frozen_fixed_mlp(split, seed: int, device: torch.device) -> FixedMLP:
    torch.manual_seed(seed)
    np.random.seed(seed)
    xs_tr, _, y_tr, m_tr, pav_tr, xs_va, _, y_va, m_va, pav_va = _extract_src_tensors(split, device)
    n_tr, n_feat = xs_tr.shape
    n_pan = len(split.panel_groups)
    bsz = 128 if n_tr < 5000 else 384
    mf_va_0 = panel_mask_to_feat_mask(torch.zeros_like(pav_va), m_va, split.num_free, split.panel_groups)
    mf_va_f = panel_mask_to_feat_mask(pav_va, m_va, split.num_free, split.panel_groups)
    y_va_np = y_va.cpu().numpy()

    cfg_f = {
        "dataset": getattr(split, "task_name", getattr(split, "direction", "clinical")),
        "num_con_features": n_feat, "num_cat_features": 0, "most_categories": 0,
        "out_dim": 2, "metric": "auroc", "max_dim": n_pan, "batchsize": bsz,
        "hidden_dim": 256, "num_hidden": 3, "epochs": 40, "lr": 1e-3, "patience": 5,
    }
    fixed_m = FixedMLP(cfg_f).to(device)
    opt = Adam(fixed_m.parameters(), lr=1e-3, weight_decay=1e-4)
    best_sc, best_st = -1e9, None
    for _ in range(38):
        fixed_m.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz):
            idx = perm[s:s + bsz]
            if len(idx) < 4:
                continue
            pm = sample_clinical_panel_masks(pav_tr[idx], device)
            mf = panel_mask_to_feat_mask(pm, m_tr[idx], split.num_free, split.panel_groups)
            mff = panel_mask_to_feat_mask(pav_tr[idx], m_tr[idx], split.num_free, split.panel_groups)
            loss = fixed_m.loss_func(xs_tr[idx], y_tr[idx], mf, mff)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        fixed_m.eval()
        with torch.no_grad():
            p0 = torch.cat([fixed_m.predict(xs_va[i:i + 2048], mf_va_0[i:i + 2048]) for i in range(0, len(xs_va), 2048)], dim=0)[:, 1].cpu().numpy()
            pf = torch.cat([fixed_m.predict(xs_va[i:i + 2048], mf_va_f[i:i + 2048]) for i in range(0, len(xs_va), 2048)], dim=0)[:, 1].cpu().numpy()
            sc = 0.25 * (roc_auc_score(y_va_np, p0) + average_precision_score(y_va_np, p0) + roc_auc_score(y_va_np, pf) + average_precision_score(y_va_np, pf))
        if sc > best_sc:
            best_sc, best_st = sc, {k: v.detach().cpu().clone() for k, v in fixed_m.state_dict().items()}
    fixed_m.load_state_dict(best_st)
    fixed_m.eval()
    for p in fixed_m.parameters():
        p.requires_grad_(False)
    return fixed_m


def fit_libra_policy_on_frozen_fixed(fixed_m: FixedMLP, split, seed: int, device: torch.device) -> tuple[LIBRAPolicyNet, float]:
    """Train LIBRA PolicyNet directly on frozen FixedMLP predictor (Scale-Aligned)."""
    torch.manual_seed(seed + 909)
    xs_tr, _, y_tr, m_tr, pav_tr, xs_va, _, y_va, m_va, pav_va = _extract_src_tensors(split, device)
    n_tr, n_feat = xs_tr.shape
    n_pan = len(split.panel_groups)
    y_va_np = y_va.cpu().numpy()

    with torch.no_grad():
        n_ref = min(n_tr, 4096)
        mf_r = panel_mask_to_feat_mask(sample_clinical_panel_masks(pav_tr[:n_ref], device), m_tr[:n_ref], split.num_free, split.panel_groups)
        p_ref = fixed_m.predict(xs_tr[:n_ref], mf_r)
    inf_gen = ExactFunctionalInfluence("auroc_auprc", 2, p_ref, y_tr[:n_ref])

    costs_t = torch.tensor(split.panel_costs, dtype=torch.float32, device=device)
    eye_p = torch.eye(n_pan, device=device)
    p2f = torch.zeros((n_pan, n_feat), device=device)
    for pi, cols in enumerate(split.panel_groups):
        p2f[pi, cols] = 1.0
    free_mask_1d = torch.zeros((1, n_feat), device=device)
    free_mask_1d[0, :split.num_free] = 1.0

    def pm_to_mf_fast(pm: torch.Tensor, md: torch.Tensor) -> torch.Tensor:
        return (free_mask_1d + (pm @ p2f)).clamp(0.0, 1.0) * md

    with torch.no_grad():
        n_cal = min(n_tr, 512)
        pm_c = sample_clinical_panel_masks(pav_tr[:n_cal], device)
        pc_o = fixed_m.predict(xs_tr[:n_cal], pm_to_mf_fast(pm_c, m_tr[:n_cal]))
        pmn_c = torch.maximum(pm_c.unsqueeze(1), eye_p.unsqueeze(0)) * pav_tr[:n_cal].unsqueeze(1)
        mfn_c = pm_to_mf_fast(pmn_c.reshape(n_cal * n_pan, n_pan), m_tr[:n_cal].unsqueeze(1).expand(n_cal, n_pan, n_feat).reshape(n_cal * n_pan, n_feat))
        pc_n = fixed_m.predict(xs_tr[:n_cal].unsqueeze(1).expand(n_cal, n_pan, n_feat).reshape(n_cal * n_pan, n_feat), mfn_c).view(n_cal, n_pan, 2)
        el_c = (1.0 - pm_c) * pav_tr[:n_cal]
        r1_c = inf_gen.compute(pc_n, pc_o.unsqueeze(1).expand_as(pc_n), mode="one_step") / costs_t.unsqueeze(0)
        rt_c = inf_gen.compute(pc_n, pc_o.unsqueeze(1).expand_as(pc_n), mode="trajectory") / costs_t.unsqueeze(0)
        cnt_c = el_c.sum().clamp_min(1.0)
        rms_u1 = float(torch.sqrt(((r1_c ** 2) * el_c).sum() / cnt_c).clamp_min(1e-5).item())
        rms_qk = float(torch.sqrt(((rt_c ** 2) * el_c).sum() / cnt_c).clamp_min(1e-5).item())

    pnet = LIBRAPolicyNet(fixed_m.in_dim, 0, 2, n_pan, n_pan, hidden_dim=256).to(device)
    pnet.scale_u1.fill_(rms_u1)
    pnet.scale_qk.fill_(rms_qk)
    tnet = LIBRAPolicyNet(fixed_m.in_dim, 0, 2, n_pan, n_pan, hidden_dim=256).to(device)
    tnet.load_state_dict(pnet.state_dict())
    tnet.eval()

    opt = torch.optim.AdamW(pnet.parameters(), lr=1.4e-3, weight_decay=1e-4)
    epochs = 28
    steps = min(85, max(30, n_tr // 256))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    @torch.no_grad()
    def eval_val_b100() -> float:
        pnet.eval()
        n_v = len(xs_va)
        pm_v = torch.zeros((n_v, n_pan), device=device)
        cap_tot = 1.00 * n_v
        spent = 0.0
        for st_cap, rk in ((0.55 * cap_tot, 2), (cap_tot, 1)):
            mf = pm_to_mf_fast(pm_v, m_va)
            inp = fixed_m.input_layer(xs_va, mf)
            pr = F.softmax(fixed_m.predictor(inp), dim=-1)
            u1, qk = pnet(inp, inp[:, :0], pr, pm_v, rem_steps=rk)
            el = (1.0 - pm_v) * pav_va
            s_pan = torch.where(el > 0.5, u1 if rk == 1 else qk, torch.full_like(u1, -1e9))
            bsc, bg = s_pan.max(dim=1)
            sc_np, g_np, pm_np = bsc.cpu().numpy(), bg.cpu().numpy(), pm_v.cpu().numpy()
            for ri in np.argsort(-sc_np):
                if sc_np[ri] < -1e8:
                    break
                g = int(g_np[ri])
                c = float(split.panel_costs[g])
                if spent + c <= st_cap + 1e-6:
                    pm_np[ri, g] = 1.0
                    spent += c
                if spent > st_cap - 0.999:
                    break
            pm_v = torch.from_numpy(pm_np).to(device)
        pv = torch.cat([fixed_m.predict(xs_va[i:i + 2048], pm_to_mf_fast(pm_v[i:i + 2048], m_va[i:i + 2048])) for i in range(0, n_v, 2048)], dim=0)[:, 1].cpu().numpy()
        return float(0.5 * roc_auc_score(y_va_np, pv) + 0.5 * average_precision_score(y_va_np, pv))

    best_sc, best_st = -1e9, {k: v.detach().cpu().clone() for k, v in pnet.state_dict().items()}
    for ep in range(1, epochs + 1):
        pnet.train()
        for _ in range(steps):
            idx = torch.randint(0, n_tr, (256,), device=device)
            xs, md, pav = xs_tr[idx], m_tr[idx], pav_tr[idx]
            b = len(idx)
            with torch.no_grad():
                n_z = b // 2
                pm_acq = torch.cat([torch.zeros((n_z, n_pan), device=device), sample_clinical_panel_masks(pav[n_z:], device)], dim=0)
                k_rem = torch.randint(1, min(3, n_pan) + 1, (b,), device=device)
                k_rem[:n_z // 2] = 1
                k_rem[n_z // 2:n_z] = min(2, n_pan)

                mf_cur = pm_to_mf_fast(pm_acq, md)
                inp_cur = fixed_m.input_layer(xs, mf_cur)
                p_cur = F.softmax(fixed_m.predictor(inp_cur), dim=-1)

                pm_next = torch.maximum(pm_acq.unsqueeze(1), eye_p.unsqueeze(0)) * pav.unsqueeze(1)
                mf_next = pm_to_mf_fast(pm_next.reshape(b * n_pan, n_pan), md.unsqueeze(1).expand(b, n_pan, n_feat).reshape(b * n_pan, n_feat))
                inp_next = fixed_m.input_layer(xs.unsqueeze(1).expand(b, n_pan, n_feat).reshape(b * n_pan, n_feat), mf_next)
                p_next = F.softmax(fixed_m.predictor(inp_next), dim=-1).view(b, n_pan, 2)

                k_next = (k_rem - 1).clamp_min(1).unsqueeze(1).expand(b, n_pan).reshape(b * n_pan)
                _, qk_tn = tnet(inp_next, inp_next[:, :0], p_next.reshape(b * n_pan, 2), pm_next.reshape(b * n_pan, n_pan), rem_steps=k_next)
                q_nr = qk_tn.view(b, n_pan, n_pan)
                el_n = (1.0 - pm_next) * pav.unsqueeze(1)
                he_n = el_n.max(dim=-1).values > 0.5
                mx_qn = torch.where(he_n, torch.where(el_n > 0.5, q_nr, torch.full_like(q_nr, -1e9)).max(dim=-1).values, torch.zeros((b, n_pan), device=device))

            elig_cur = (1.0 - pm_acq) * pav
            denom = elig_cur.sum().clamp_min(1.0)
            pred_u1, pred_qk, log_pbar = pnet.forward_with_pbar(inp_cur, inp_cur[:, :0], p_cur, pm_acq, rem_steps=k_rem)
            l_pbar = (-(p_next.detach() * log_pbar).sum(dim=-1) * elig_cur).sum() / denom
            with torch.no_grad():
                if ep >= 2:
                    _, _, log_pb_ref = tnet.forward_with_pbar(inp_cur, inp_cur[:, :0], p_cur, pm_acq, rem_steps=k_rem)
                    p_base = log_pb_ref.exp()
                else:
                    p_base = p_cur.unsqueeze(1).expand_as(p_next)
                r_1step = inf_gen.compute(p_next, p_base, mode="one_step") / costs_t.unsqueeze(0)
                r_traj = inf_gen.compute(p_next, p_base, mode="trajectory") / costs_t.unsqueeze(0)
                kf = k_rem.float().unsqueeze(1)
                y_qk = torch.where((k_rem == 1).view(b, 1), 0.5 * r_traj, ((kf - 0.5) / kf) * r_traj + ((kf - 1.0) / kf) * mx_qn)

            loss = ((((pred_u1 - r_1step) / rms_u1) ** 2) * elig_cur).sum() / denom + ((((pred_qk - y_qk) / rms_qk) ** 2) * elig_cur).sum() / denom + 0.5 * l_pbar
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pnet.parameters(), 5.0)
            opt.step()
            with torch.no_grad():
                for pt, pp in zip(tnet.parameters(), pnet.parameters()):
                    pt.data.mul_(0.92).add_(pp.data, alpha=0.08)
        sched.step()
        if ep >= 4 and (ep % 3 == 0 or ep == epochs):
            sc = eval_val_b100()
            if sc > best_sc + 1e-5:
                best_sc = sc
                best_st = {k: v.detach().cpu().clone() for k, v in pnet.state_dict().items()}
    pnet.load_state_dict(best_st)
    pnet.eval()
    return pnet, best_sc
