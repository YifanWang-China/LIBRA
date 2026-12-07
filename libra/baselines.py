"""Standalone SOTA Active Feature Acquisition Baseline Suite (MIT-licensed vendoring).

Supports:
  - FixedMLP   (Static greedy trajectory + entropy triage)
  - SEFA       (Norcliffe et al., ICML 2025: Stochastic feature-wise encoder + sensitivity)
  - DIME       (Gadgil et al., ICLR 2024: Discriminative CMI value network)
  - GDFS       (Covert et al., ICML 2023: Concrete / Gumbel-Softmax dynamic selection)
  - AACO_kNN   (Valancius et al., ICML 2024: k-NN counterfactual acquisition on FixedMLP)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import auc as sk_auc
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import RelaxedOneHotCategorical
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from libra.core import compute_group_avail, eval_metric, groups_to_feat_mask
from libra.datasets import BenchmarkSplit
from libra.third_party.sefa.constants import cooldown, lr_factor, min_lr
from libra.third_party.sefa.dime import DIME
from libra.third_party.sefa.fixed_mlp import FixedMLP
from libra.third_party.sefa.gdfs import GDFS
from libra.third_party.sefa.sefa import SEFA

CFG_ROOT = Path(__file__).resolve().parent / "third_party" / "sefa" / "configs"


def _load_sefa_config(model_dir: str, config_num: int, split: BenchmarkSplit) -> dict:
    cfg_path = CFG_ROOT / model_dir / f"config{config_num}.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.update({
        "dataset": split.name,
        "num_con_features": split.num_con,
        "num_cat_features": split.num_cat,
        "most_categories": split.most_categories,
        "out_dim": split.out_dim,
        "metric": split.metric,
        "max_dim": split.max_budget,
    })
    if len(split.X_train_std) >= 25000 and cfg.get("batchsize", 128) < 256:
        cfg["batchsize"] = 256
    return cfg


class OfficialBaselinePolicy:
    """Unified adapter around official SEFA / DIME / GDFS / FixedMLP models."""

    def __init__(self, kind: str, model: nn.Module, split: BenchmarkSplit, use_cdf: bool):
        self.kind = kind
        self.model = model.eval()
        self.groups = split.groups
        self.num_groups = len(split.groups)
        self.num_features = split.num_con + split.num_cat
        self.costs = torch.tensor(split.costs, dtype=torch.float32, device=model.device)
        self.use_cdf = use_cdf
        self.group_order_scores: torch.Tensor | None = None

    def _pick_x(self, x_std: torch.Tensor, x_cdf: torch.Tensor) -> torch.Tensor:
        return x_cdf if self.use_cdf else x_std

    @torch.no_grad()
    def predict_proba(self, x_std: torch.Tensor, x_cdf: torch.Tensor, mask_feat: torch.Tensor) -> torch.Tensor:
        x = self._pick_x(x_std, x_cdf)
        out = []
        for s in range(0, len(x), 2048):
            out.append(self.model.predict(x[s:s + 2048], mask_feat[s:s + 2048]))
        return torch.cat(out, dim=0)

    @torch.no_grad()
    def score_groups(
        self,
        x_std: torch.Tensor,
        x_cdf: torch.Tensor,
        mask_feat: torch.Tensor,
        mask_group_acq: torch.Tensor,
        mask_group_avail: torch.Tensor,
        rem_steps: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._pick_x(x_std, x_cdf)
        elig = (1.0 - mask_group_acq) * mask_group_avail
        if self.kind == "fixed_mlp":
            assert self.group_order_scores is not None
            g_scores = self.group_order_scores.unsqueeze(0).expand(len(x), -1).clone()
            g_masked = torch.where(elig > 0.5, g_scores, torch.full_like(g_scores, -1e9))
            probs = self.predict_proba(x_std, x_cdf, mask_feat)
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
            has_elig = elig.max(dim=1).values > 0.5
            priority = torch.where(has_elig, ent, torch.full_like(ent, -1e9))
            return g_masked, priority

        feat_scores_list = []
        chunk = 1024 if self.kind == "sefa" else 4096
        for s in range(0, len(x), chunk):
            feat_scores_list.append(self.model.calculate_acquisition_scores(x[s:s + chunk], mask_feat[s:s + chunk]))
        feat_scores = torch.cat(feat_scores_list, dim=0)
        feat_scores = feat_scores - feat_scores.min(dim=1, keepdim=True).values

        if self.num_groups == self.num_features and all(len(g) == 1 and g[0] == i for i, g in enumerate(self.groups)):
            g_scores = feat_scores / self.costs.unsqueeze(0)
        else:
            g_scores = torch.zeros((len(x), self.num_groups), device=x.device)
            for gi, cols in enumerate(self.groups):
                g_scores[:, gi] = feat_scores[:, cols].sum(dim=1) / self.costs[gi]

        g_masked = torch.where(elig > 0.5, g_scores, torch.full_like(g_scores, -1e9))
        return g_masked, g_masked.max(dim=1).values


@torch.no_grad()
def _eval_group_zero_acq(policy: OfficialBaselinePolicy, split: BenchmarkSplit, device: torch.device) -> float:
    x_s, x_c, m_d = split.X_val_std.to(device), split.X_val_cdf.to(device), split.M_val.to(device)
    m_av = compute_group_avail(m_d, split.groups)
    mg = torch.zeros((len(x_s), len(split.groups)), device=device)
    mf = torch.zeros_like(m_d)
    vals = [eval_metric(policy.predict_proba(x_s, x_c, mf), split.y_val, split.metric)]
    for step in range(split.max_budget):
        sc, _ = policy.score_groups(x_s, x_c, mf, mg, m_av, rem_steps=split.max_budget - step)
        mg.scatter_(1, sc.argmax(dim=1, keepdim=True), 1.0)
        mf = groups_to_feat_mask(mg, split.groups, mf.shape[1]) * m_d
        vals.append(eval_metric(policy.predict_proba(x_s, x_c, mf), split.y_val, split.metric))
    return float(sk_auc(np.arange(split.max_budget + 1), np.asarray(vals)) / split.max_budget)


def fit_official_sefa(split: BenchmarkSplit, seed: int, device: torch.device) -> OfficialBaselinePolicy:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    cfg = _load_sefa_config("sefa", split.sefa_config_num, split)
    model = SEFA(cfg).to(device)
    pol = OfficialBaselinePolicy("sefa", model, split, use_cdf=True)

    x_tr, y_tr, m_tr = split.X_train_cdf.to(device), split.y_train.to(device), split.M_train.to(device)
    n_tr, bsz = len(x_tr), cfg["batchsize"]
    opt = Adam(model.parameters(), lr=cfg["lr"])
    sched = ReduceLROnPlateau(opt, mode="max", factor=lr_factor, cooldown=cooldown, min_lr=min_lr, patience=cfg["patience"])
    best_score, best_state, stale = -1e9, None, 0

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz):
            idx = perm[s:s + bsz]
            if len(idx) < 2:
                continue
            x, y, md = x_tr[idx], y_tr[idx], m_tr[idx]
            opt.zero_grad(set_to_none=True)
            if len(split.groups) != model.num_features:
                gm = (torch.rand((len(x), len(split.groups)), device=device) > torch.rand((len(x), 1), device=device)).float()
                msub = groups_to_feat_mask(gm, split.groups, model.num_features) * md
            else:
                msub = model.subsample_mask(md)
            loss = model.loss_func(x, y, msub, md)
            loss.backward()
            opt.step()

        model.eval()
        if epoch % 2 == 0 or epoch == 1:
            val_auc = _eval_group_zero_acq(pol, split, device)
            sched.step(val_auc)
            if val_auc > best_score + 1e-5:
                best_score = val_auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 2
                if stale >= max(14, cfg["patience"] * 4):
                    break

    model.load_state_dict(best_state)
    model.eval()
    return pol


def fit_official_fixed_mlp(split: BenchmarkSplit, seed: int, device: torch.device) -> OfficialBaselinePolicy:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    cfg = _load_sefa_config("fixed_mlp", split.fixed_config_num, split)
    model = FixedMLP(cfg).to(device)
    pol = OfficialBaselinePolicy("fixed_mlp", model, split, use_cdf=False)

    x_tr, y_tr, m_tr = split.X_train_std.to(device), split.y_train.to(device), split.M_train.to(device)
    x_va, m_va = split.X_val_std.to(device), split.M_val.to(device)
    n_tr, bsz = len(x_tr), cfg["batchsize"]

    opt = Adam(model.parameters(), lr=cfg["lr"])
    sched = ReduceLROnPlateau(opt, mode="max", factor=lr_factor, cooldown=cooldown, min_lr=min_lr, patience=cfg["patience"])
    best_val, best_state, stale = -1e9, None, 0

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz):
            idx = perm[s:s + bsz]
            if len(idx) < 2:
                continue
            x, y, md = x_tr[idx], y_tr[idx], m_tr[idx]
            opt.zero_grad(set_to_none=True)
            if len(split.groups) != model.num_features:
                gm = (torch.rand((len(x), len(split.groups)), device=device) > torch.rand((len(x), 1), device=device)).float()
                msub = groups_to_feat_mask(gm, split.groups, model.num_features) * md
            else:
                msub = model.subsample_mask(md)
            loss = model.loss_func(x, y, msub, md)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            v_full = eval_metric(pol.predict_proba(x_va, x_va, m_va), split.y_val, split.metric)
            gm_half = (torch.rand((len(x_va), len(split.groups)), device=device) < 0.35).float()
            m_half = groups_to_feat_mask(gm_half, split.groups, model.num_features) * m_va
            v_half = eval_metric(pol.predict_proba(x_va, x_va, m_half), split.y_val, split.metric)
            val_m = 0.5 * (v_full + v_half)
        sched.step(val_m)
        if val_m > best_val + 1e-5:
            best_val = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= max(16, cfg["patience"] * 4):
                break

    model.load_state_dict(best_state)
    model.eval()

    n_sub = min(n_tr, 6000)
    x_tr_s, m_tr_s, y_tr_s = x_tr[:n_sub], m_tr[:n_sub], split.y_train[:n_sub]
    rem_groups = list(range(len(split.groups)))
    chosen_groups: list[int] = []
    with torch.no_grad():
        for _ in range(min(len(split.groups), split.max_budget + 2)):
            if len(rem_groups) <= 1:
                break
            best_g, best_m = rem_groups[0], -1e9
            for g in rem_groups:
                gm = torch.zeros((n_sub, len(split.groups)), device=device)
                gm[:, chosen_groups + [g]] = 1.0
                mf = groups_to_feat_mask(gm, split.groups, model.num_features) * m_tr_s
                sc = eval_metric(pol.predict_proba(x_tr_s, x_tr_s, mf), y_tr_s, split.metric)
                if sc > best_m:
                    best_m, best_g = sc, g
            chosen_groups.append(best_g)
            rem_groups.remove(best_g)
    chosen_groups.extend(rem_groups)

    g_order = torch.zeros(len(split.groups), dtype=torch.float32, device=device)
    for rank, gi in enumerate(chosen_groups):
        g_order[gi] = float(len(split.groups) - rank)
    pol.group_order_scores = g_order
    return pol


def fit_official_dime(split: BenchmarkSplit, seed: int, device: torch.device) -> OfficialBaselinePolicy:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    cfg = _load_sefa_config("dime", split.dime_config_num, split)
    model = DIME(cfg).to(device)
    pol = OfficialBaselinePolicy("dime", model, split, use_cdf=False)

    x_tr, y_tr, m_tr = split.X_train_std.to(device), split.y_train.to(device), split.M_train.to(device)
    x_va, m_va = split.X_val_std.to(device), split.M_val.to(device)
    n_tr, bsz = len(x_tr), cfg["batchsize"]

    opt = Adam(model.parameters(), lr=cfg["pretrain_lr"])
    best_pre_state, best_pre, stale = None, -1e9, 0
    for epoch in range(1, cfg["pretrain_epochs"] + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz):
            idx = perm[s:s + bsz]
            if len(idx) < 2:
                continue
            x, y, md = x_tr[idx], y_tr[idx], m_tr[idx]
            opt.zero_grad(set_to_none=True)
            msub = model.subsample_mask(md)
            loss = F.cross_entropy(model.predictor(x, msub), y)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vm = eval_metric(pol.predict_proba(x_va, x_va, m_va), split.y_val, split.metric)
        if vm > best_pre + 1e-5:
            best_pre, best_pre_state, stale = vm, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= max(14, cfg["patience"] * 4):
                break

    best_auc_state, best_hard_auc = best_pre_state, -1e9
    n_g = len(split.groups)
    is_grouped = n_g != model.num_features
    for temp in cfg["temp_initial"] * np.geomspace(1.0, 0.1, 5):
        model.load_state_dict(best_auc_state)
        opt = Adam(model.parameters(), lr=cfg["lr"])
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for s in range(0, n_tr, bsz):
                idx = perm[s:s + bsz]
                if len(idx) < 2:
                    continue
                x, y, md = x_tr[idx], y_tr[idx], m_tr[idx]
                opt.zero_grad(set_to_none=True)
                mg_av = compute_group_avail(md, split.groups)
                mg_acq = torch.zeros((len(x), n_g), device=device)
                mf_acq = torch.zeros_like(md)
                with torch.no_grad():
                    y_hat_full = F.softmax(model.predictor(x, md), dim=-1)
                for _ in range(split.max_budget):
                    val_f = model.value_network(x, mf_acq)
                    val_g = torch.stack([val_f[:, cols].mean(dim=1) for cols in split.groups], dim=1) if is_grouped else val_f
                    elig = mg_av * (1.0 - mg_acq)
                    logits_g = val_g * elig - 1e6 * (1.0 - elig)
                    no_elig = elig.sum(dim=1, keepdim=True) < 0.5
                    logits_safe = torch.where(no_elig, (1.0 - mg_acq) * 10.0, logits_g)
                    g_pick = (logits_safe + (1.0 - mg_acq) * 1e6).argmax(dim=-1)
                    mg_next = torch.max(mg_acq, F.one_hot(g_pick, num_classes=n_g).float())
                    mf_next = groups_to_feat_mask(mg_next, split.groups, model.num_features) * md
                    with torch.no_grad():
                        cur_ce = F.cross_entropy(model.predictor(x, mf_acq), y_hat_full, reduction="none")
                        nxt_ce = F.cross_entropy(model.predictor(x, mf_next), y_hat_full, reduction="none")
                        gain = (cur_ce - nxt_ce).clamp_min(0.0)
                    pred_g = val_g.gather(1, g_pick.unsqueeze(1)).squeeze(1)
                    loss = F.mse_loss(pred_g, gain)
                    loss.backward()
                    mg_acq, mf_acq = mg_next, mf_next
                opt.step()
            model.eval()
            val_auc = _eval_group_zero_acq(pol, split, device)
            if val_auc > best_hard_auc:
                best_hard_auc = val_auc
                best_auc_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_auc_state)
    model.eval()
    return pol


def fit_official_gdfs(split: BenchmarkSplit, seed: int, device: torch.device) -> OfficialBaselinePolicy:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    cfg = _load_sefa_config("gdfs", split.gdfs_config_num, split)
    model = GDFS(cfg).to(device)
    pol = OfficialBaselinePolicy("gdfs", model, split, use_cdf=False)

    x_tr, y_tr, m_tr = split.X_train_std.to(device), split.y_train.to(device), split.M_train.to(device)
    x_va, m_va = split.X_val_std.to(device), split.M_val.to(device)
    n_tr, bsz = len(x_tr), cfg["batchsize"]

    opt = Adam(model.parameters(), lr=cfg["pretrain_lr"])
    best_pre_state, best_pre, stale = None, -1e9, 0
    for epoch in range(1, cfg["pretrain_epochs"] + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz):
            idx = perm[s:s + bsz]
            if len(idx) < 2:
                continue
            x, y, md = x_tr[idx], y_tr[idx], m_tr[idx]
            opt.zero_grad(set_to_none=True)
            msub = model.subsample_mask(md)
            loss = F.cross_entropy(model.predictor(x, msub), y)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vm = eval_metric(pol.predict_proba(x_va, x_va, m_va), split.y_val, split.metric)
        if vm > best_pre + 1e-5:
            best_pre, best_pre_state, stale = vm, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= max(14, cfg["patience"] * 4):
                break

    best_auc_state, best_hard_auc = best_pre_state, -1e9
    n_g = len(split.groups)
    is_grouped = n_g != model.num_features
    for temp in cfg["temp_initial"] * np.geomspace(1.0, 0.1, 5):
        model.load_state_dict(best_auc_state)
        opt = Adam(model.parameters(), lr=cfg["lr"])
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for s in range(0, n_tr, bsz):
                idx = perm[s:s + bsz]
                if len(idx) < 2:
                    continue
                x, y, md = x_tr[idx], y_tr[idx], m_tr[idx]
                opt.zero_grad(set_to_none=True)
                mg_av = compute_group_avail(md, split.groups)
                mg_acq = torch.zeros((len(x), n_g), device=device)
                mf_acq = torch.zeros_like(md)
                for _ in range(split.max_budget):
                    sel_f = model.selector(x, mf_acq)
                    sel_g = torch.stack([sel_f[:, cols].mean(dim=1) for cols in split.groups], dim=1) if is_grouped else sel_f
                    elig = mg_av * (1.0 - mg_acq)
                    logits_g = sel_g * elig - 1e6 * (1.0 - elig)
                    no_elig = elig.sum(dim=1, keepdim=True) < 0.5
                    logits_safe = torch.where(no_elig, (1.0 - mg_acq) * 10.0, logits_g)
                    g_soft = torch.max(mg_acq, RelaxedOneHotCategorical(float(temp), logits=logits_safe).rsample())
                    mf_soft = groups_to_feat_mask(g_soft, split.groups, model.num_features) * md
                    loss = F.cross_entropy(model.predictor(x, mf_soft), y) / split.max_budget
                    loss.backward()
                    hard_pick = (logits_g + (1.0 - mg_acq) * 1e6).argmax(dim=-1)
                    mg_acq = torch.max(mg_acq, F.one_hot(hard_pick, num_classes=n_g).float())
                    mf_acq = groups_to_feat_mask(mg_acq, split.groups, model.num_features) * md
                opt.step()
            model.eval()
            val_auc = _eval_group_zero_acq(pol, split, device)
            if val_auc > best_hard_auc:
                best_hard_auc = val_auc
                best_auc_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_auc_state)
    model.eval()
    return pol


class AACOkNNPolicy:
    """Non-parametric k-NN counterfactual 1-step acquisition (Valancius et al., ICML 2024)."""

    def __init__(self, base_fixed: OfficialBaselinePolicy, split: BenchmarkSplit, seed: int = 0, max_ref: int = 1536, k_neighbors: int = 40):
        self.model = base_fixed.model.eval()
        self.device = self.model.device
        self.groups = split.groups
        self.num_groups = len(split.groups)
        self.num_features = split.num_con + split.num_cat
        self.costs = torch.tensor(split.costs, dtype=torch.float32, device=self.device)
        self.k_neighbors = k_neighbors

        rng = np.random.default_rng(seed + 27182)
        n_tr = len(split.X_train_std)
        idx = rng.choice(n_tr, size=min(n_tr, max_ref), replace=False)
        rt = torch.from_numpy(idx).long()
        self.X_ref = split.X_train_std[rt].to(self.device)
        self.M_ref = split.M_train[rt].to(self.device)
        self.R_feat = self.X_ref * self.M_ref
        self.R_sq = (self.R_feat ** 2).sum(dim=-1)

    @torch.no_grad()
    def predict_proba(self, x_std: torch.Tensor, x_cdf: torch.Tensor, mask_feat: torch.Tensor) -> torch.Tensor:
        out = []
        for s in range(0, len(x_std), 2048):
            out.append(self.model.predict(x_std[s:s + 2048], mask_feat[s:s + 2048]))
        return torch.cat(out, dim=0)

    @torch.no_grad()
    def score_groups(self, x_std: torch.Tensor, x_cdf: torch.Tensor, mask_feat: torch.Tensor, mask_group_acq: torch.Tensor, mask_group_avail: torch.Tensor, rem_steps: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        n_tot = len(x_std)
        out_s = torch.full((n_tot, self.num_groups), -1e9, device=self.device)
        for s in range(0, n_tot, 64):
            e = min(s + 64, n_tot)
            xs, mf, mg_a, mg_av = x_std[s:e], mask_feat[s:e], mask_group_acq[s:e], mask_group_avail[s:e]
            b = e - s
            q_feat = xs * mf
            dist_sq = (q_feat ** 2).sum(dim=-1, keepdim=True) + (mf @ (self.R_feat.T ** 2)) - 2.0 * (q_feat @ self.R_feat.T)
            _, nn_idx = torch.topk(dist_sq, k=min(self.k_neighbors, len(self.X_ref)), dim=1, largest=False)
            p_cur = self.model.predict(xs, mf)
            ent_cur = -(p_cur * torch.log(p_cur.clamp_min(1e-12))).sum(dim=-1)
            elig = (1.0 - mg_a) * mg_av
            for gi, cols in enumerate(self.groups):
                if not (elig[:, gi] > 0.5).any():
                    continue
                x_imp = xs.unsqueeze(1).expand(b, self.k_neighbors, -1).clone()
                x_imp[:, :, cols] = self.X_ref[nn_idx][:, :, cols]
                mf_nxt = mf.clone()
                mf_nxt[:, cols] = 1.0
                mf_rep = mf_nxt.unsqueeze(1).expand(b, self.k_neighbors, -1).reshape(b * self.k_neighbors, -1)
                p_nxt = self.model.predict(x_imp.reshape(b * self.k_neighbors, -1), mf_rep).view(b, self.k_neighbors, -1)
                ent_nxt = -(p_nxt * torch.log(p_nxt.clamp_min(1e-12))).sum(dim=-1).mean(dim=1)
                out_s[s:e, gi] = torch.where(elig[:, gi] > 0.5, (ent_cur - ent_nxt).clamp_min(0.0) / self.costs[gi], torch.full((b,), -1e9, device=self.device))
        return out_s, out_s.max(dim=1).values
