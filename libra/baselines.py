"""Standalone SOTA Active Feature Acquisition Baseline Suite (MIT-licensed vendoring).

Supports all 7 comparator methods evaluated in the LIBRA study:
  - FixedMLP       (Static greedy global trajectory + entropy triage)
  - SEFA           (Norcliffe et al., ICML 2025: Stochastic feature-wise encoder + sensitivity)
  - DIME           (Gadgil et al., ICLR 2024: Discriminative CMI value network)
  - GDFS           (Covert et al., ICML 2023: Concrete / Gumbel-Softmax dynamic selection)
  - AACO_kNN       (Valancius et al., ICML 2024: Non-parametric k-NN counterfactual acquisition)
  - EDDI_CMI       (Ma et al., ICML 2019: Partial-VAE PointNet-Plus generative CMI acquisition)
  - LIBRA_SamePred (Pure policy check: LIBRA's Exact Functional Influence + Trapezoidal Bellman Net
                    trained directly on frozen FixedMLP — zero predictor difference)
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

from libra.core import (
    ExactFunctionalInfluence,
    LIBRAPolicyNet,
    _sample_random_group_masks,
    _sample_singleton_group_masks,
    compute_group_avail,
    eval_metric,
    groups_to_feat_mask,
)
from libra.datasets import BenchmarkSplit
from libra.third_party.sefa.constants import cooldown, log_eps, lr_factor, min_lr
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
        elig = (1.0 - mg) * m_av
        has_e = elig.max(dim=1, keepdim=True).values > 0.5
        safe = torch.where(has_e, sc, (1.0 - mg) * 1e-3 - mg * 1e9)
        mg.scatter_(1, safe.argmax(dim=1, keepdim=True), 1.0)
        mf = groups_to_feat_mask(mg, split.groups, mf.shape[1]) * m_d
        vals.append(eval_metric(policy.predict_proba(x_s, x_c, mf), split.y_val, split.metric))
    return float(sk_auc(np.arange(split.max_budget + 1), np.asarray(vals)) / max(1, split.max_budget))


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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
    sched = ReduceLROnPlateau(opt, mode="max", factor=lr_factor, cooldown=cooldown, min_lr=min_lr, patience=cfg["patience"])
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
            if len(split.groups) != model.num_features:
                gm = (torch.rand((len(x), len(split.groups)), device=device) > torch.rand((len(x), 1), device=device)).float()
                msub = groups_to_feat_mask(gm, split.groups, model.num_features) * md
            else:
                msub = model.subsample_mask(md)
            loss = F.cross_entropy(model.predictor(x, msub), y)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vm = eval_metric(pol.predict_proba(x_va, x_va, m_va), split.y_val, split.metric)
        sched.step(vm)
        if vm > best_pre + 1e-5:
            best_pre = vm
            best_pre_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= max(14, cfg["patience"] * 3):
                break

    best_auc_state = best_pre_state
    best_hard_auc = -1e9
    eps_prog = cfg["eps_initial"] * np.array([1.0, 0.25, 0.05, 0.005])
    n_g = len(split.groups)
    is_grouped = n_g != model.num_features

    for eps in eps_prog:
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

                p_prev = model.predictor(x, mf_acq)
                loss_prev = F.cross_entropy(p_prev, y, reduction="none")
                (loss_prev.mean() / (split.max_budget + 1)).backward()
                loss_prev = loss_prev.detach()

                for _ in range(split.max_budget):
                    prob_prev = F.softmax(p_prev, dim=-1).detach()
                    h_prev = -torch.sum(prob_prev * torch.log(prob_prev + log_eps), dim=-1, keepdim=True).detach()
                    cmi_f = h_prev * model.value(x, mf_acq)
                    cmi_g = torch.stack([cmi_f[:, cols].mean(dim=1) for cols in split.groups], dim=1) if is_grouped else cmi_f
                    elig_g = (1.0 - mg_acq) * mg_av
                    cmi_masked = cmi_g * elig_g + (1.0 - mg_acq) * 1e-6
                    cmi_max = F.one_hot(cmi_masked.argmax(dim=-1), num_classes=n_g).float()
                    unif = F.one_hot((torch.rand_like(cmi_g) * elig_g + (1.0 - mg_acq) * 1e-6).argmax(dim=-1), num_classes=n_g).float()
                    choose_greedy = torch.bernoulli(torch.full((len(x), 1), float(1.0 - eps), device=device))
                    g_upd = choose_greedy * cmi_max + (1.0 - choose_greedy) * unif
                    mg_acq = torch.max(mg_acq, g_upd)
                    mf_acq = groups_to_feat_mask(mg_acq, split.groups, model.num_features) * md

                    p_next = model.predictor(x, mf_acq)
                    loss_next = F.cross_entropy(p_next, y, reduction="none")
                    (loss_next.mean() / (split.max_budget + 1)).backward()
                    delta = (loss_prev - loss_next).detach()
                    cmi_pred = (cmi_g * g_upd).sum(dim=-1)
                    (((cmi_pred - delta) ** 2).mean() / split.max_budget).backward()
                    loss_prev = loss_next.detach()
                    p_prev = p_next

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
            if len(split.groups) != model.num_features:
                gm = (torch.rand((len(x), len(split.groups)), device=device) > torch.rand((len(x), 1), device=device)).float()
                msub = groups_to_feat_mask(gm, split.groups, model.num_features) * md
            else:
                msub = model.subsample_mask(md)
            loss = F.cross_entropy(model.predictor(x, msub), y)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vm = eval_metric(pol.predict_proba(x_va, x_va, m_va), split.y_val, split.metric)
        if vm > best_pre + 1e-5:
            best_pre = vm
            best_pre_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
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
                    hard_pick = logits_safe.argmax(dim=-1)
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
    """Non-parametric k-NN counterfactual acquisition (Valancius et al., ICML 2024) on FixedMLP."""

    def __init__(
        self,
        base_fixed: OfficialBaselinePolicy,
        split: BenchmarkSplit,
        seed: int = 0,
        max_ref: int = 1536,
        k_neighbors: int = 40,
    ):
        self.base = base_fixed
        self.model: FixedMLP = base_fixed.model.eval()
        self.device = self.model.device
        self.groups = split.groups
        self.num_groups = len(split.groups)
        self.num_con = split.num_con
        self.num_cat = split.num_cat
        self.num_features = split.num_con + split.num_cat
        self.costs = torch.tensor(split.costs, dtype=torch.float32, device=self.device)
        self.k_neighbors = k_neighbors

        rng = np.random.default_rng(seed + 27182)
        y_np = split.y_train.cpu().numpy()
        classes = np.unique(y_np)
        chosen = []
        per_c = max(1, max_ref // len(classes))
        for c in classes:
            ic = np.flatnonzero(y_np == c)
            rng.shuffle(ic)
            chosen.append(ic[:per_c])
        ref_idx = np.concatenate(chosen)
        if len(ref_idx) < min(len(y_np), max_ref):
            rest = np.setdiff1d(np.arange(len(y_np)), ref_idx, assume_unique=False)
            rng.shuffle(rest)
            ref_idx = np.concatenate([ref_idx, rest[:max_ref - len(ref_idx)]])
        rng.shuffle(ref_idx)
        rt = torch.from_numpy(ref_idx).long()

        self.X_ref = split.X_train_std[rt].to(self.device)
        self.M_ref = split.M_train[rt].to(self.device)
        self.n_ref = len(self.X_ref)
        self.M_ref_group = compute_group_avail(self.M_ref, self.groups)
        self.R_feat = self._encode_dist_features(self.X_ref, self.M_ref)
        self.R_sq = (self.R_feat ** 2).sum(dim=-1)
        self._step0_cache: torch.Tensor | None = None

    def _encode_dist_features(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        w_dim = max(1, (self.base.model.in_dim - 2 * self.num_con) // max(1, self.num_cat)) if self.num_cat > 0 else 1
        out = torch.zeros((len(x), self.num_features, w_dim), device=x.device)
        if self.num_con > 0:
            out[:, :self.num_con, 0] = x[:, :self.num_con] * m[:, :self.num_con]
        if self.num_cat > 0:
            for ci in range(self.num_cat):
                fi = self.num_con + ci
                cats = torch.clamp(x[:, fi].long() + 1, 0, w_dim - 1)
                oh = F.one_hot(cats, num_classes=w_dim).float() * (1.0 / np.sqrt(2.0))
                out[:, fi, :] = oh * m[:, fi:fi + 1]
        return out

    @torch.no_grad()
    def predict_proba(self, x_std: torch.Tensor, x_cdf: torch.Tensor, mask_feat: torch.Tensor) -> torch.Tensor:
        return self.base.predict_proba(x_std, x_cdf, mask_feat)

    @staticmethod
    def _kl_div(p_k: torch.Tensor, p_bar: torch.Tensor) -> torch.Tensor:
        return (p_k * (torch.log(p_k.clamp_min(1e-12)) - torch.log(p_bar.clamp_min(1e-12)))).sum(dim=-1).clamp_min(0.0)

    @torch.no_grad()
    def _eval_candidates_1step(self, x_q: torch.Tensor, mf_q: torch.Tensor, idx_k: torch.Tensor) -> torch.Tensor:
        bsz, k_len = idx_k.shape
        x_r = self.X_ref[idx_k]
        m_r = self.M_ref[idx_k]
        out_p = torch.empty((bsz, k_len, self.num_groups, self.model.out_dim), device=self.device)
        g_chunk = max(1, 65536 // max(1, bsz * k_len))
        for gs in range(0, self.num_groups, g_chunk):
            ge = min(gs + g_chunk, self.num_groups)
            gc_len = ge - gs
            x_rep = x_q[:, None, None, :].expand(bsz, k_len, gc_len, self.num_features).clone()
            m_rep = mf_q[:, None, None, :].expand(bsz, k_len, gc_len, self.num_features).clone()
            for off, gi in enumerate(range(gs, ge)):
                cols = self.groups[gi]
                x_rep[:, :, off, cols] = x_r[:, :, cols]
                m_rep[:, :, off, cols] = torch.maximum(m_rep[:, :, off, cols], m_r[:, :, cols])
            flat_p = self.model.predict(x_rep.reshape(-1, self.num_features), m_rep.reshape(-1, self.num_features))
            out_p[:, :, gs:ge, :] = flat_p.view(bsz, k_len, gc_len, -1)
        return out_p

    @torch.no_grad()
    def _score_empty(self) -> torch.Tensor:
        if self._step0_cache is not None:
            return self._step0_cache
        k0 = min(self.n_ref, 128)
        idx = torch.linspace(0, self.n_ref - 1, steps=k0, device=self.device).long()
        x0 = torch.zeros((1, self.num_features), device=self.device)
        m0 = torch.zeros((1, self.num_features), device=self.device)
        p1 = self._eval_candidates_1step(x0, m0, idx.unsqueeze(0)).squeeze(0)
        mav = self.M_ref_group[idx]
        n_obs = mav.sum(dim=0).clamp_min(1.0)
        wk = mav / n_obs.unsqueeze(0)
        pbar = (wk.unsqueeze(-1) * p1).sum(dim=0, keepdim=True)
        v1_cond = (wk * self._kl_div(p1, pbar)).sum(dim=0)
        tot = v1_cond / self.costs
        self._step0_cache = tot
        return tot

    @torch.no_grad()
    def score_groups(
        self,
        x_std: torch.Tensor,
        x_cdf: torch.Tensor,
        mask_feat: torch.Tensor,
        mask_group_acq: torch.Tensor,
        mask_group_avail: torch.Tensor,
        rem_steps: int = 1,
        chunk_size: int = 80,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tot = len(x_std)
        if torch.all(mask_feat == 0):
            s0 = self._score_empty().unsqueeze(0).expand(n_tot, -1).clone()
            elig = (1.0 - mask_group_acq) * mask_group_avail
            sm = torch.where(elig > 0.5, s0, torch.full_like(s0, -1e9))
            return sm, sm.max(dim=1).values

        out_s = torch.empty((n_tot, self.num_groups), device=self.device)
        out_b = torch.empty(n_tot, device=self.device)
        k_eff = min(self.k_neighbors, self.n_ref)

        for start in range(0, n_tot, chunk_size):
            end = min(start + chunk_size, n_tot)
            xq, mf = x_std[start:end], mask_feat[start:end]
            mg_acq, mg_av = mask_group_acq[start:end], mask_group_avail[start:end]
            bsz = len(xq)

            obs_cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
            wf = mf / obs_cnt
            qf = self._encode_dist_features(xq, mf)
            q_sq = (wf * (qf ** 2).sum(dim=-1)).sum(dim=-1, keepdim=True)
            r_sq = wf @ self.R_sq.T
            cross = (wf.unsqueeze(-1) * qf).reshape(bsz, -1) @ self.R_feat.reshape(self.n_ref, -1).T
            dist2 = (q_sq + r_sq - 2.0 * cross).clamp_min(0.0)

            _, knn_idx = dist2.topk(k_eff, dim=1, largest=False)
            w_tot = torch.full((bsz, k_eff), 1.0 / float(k_eff), device=self.device)
            p_1step = self._eval_candidates_1step(xq, mf, knn_idx)
            m_rg = self.M_ref_group[knn_idx]
            w_eff = w_tot.unsqueeze(-1) * m_rg
            pi_bg = w_eff.sum(dim=1)
            w_norm = w_eff / pi_bg.unsqueeze(1).clamp_min(1e-8)

            p_bar = (w_norm.unsqueeze(-1) * p_1step).sum(dim=1, keepdim=True)
            dk = self._kl_div(p_1step, p_bar)
            v1_cond = (w_norm * dk).sum(dim=1)
            elig = (1.0 - mg_acq) * mg_av
            raw_u = v1_cond / self.costs.unsqueeze(0)
            sm = torch.where(elig > 0.5, raw_u, torch.full_like(raw_u, -1e9))
            out_s[start:end] = sm
            out_b[start:end] = sm.max(dim=1).values

        return out_s, out_b


class PartialVAEClassifier(nn.Module):
    """PointNet-Plus Partial-VAE (Ma et al., ICML 2019) for generative CMI feature acquisition."""

    def __init__(
        self,
        num_con: int,
        num_cat: int,
        most_categories: int,
        out_dim: int,
        latent_dim: int = 32,
        feat_emb_dim: int = 32,
        hidden_dim: int = 192,
    ):
        super().__init__()
        self.num_con = num_con
        self.num_cat = num_cat
        self.num_features = num_con + num_cat
        self.most_categories = most_categories
        self.out_dim = out_dim
        self.latent_dim = latent_dim

        self.feat_id_emb = nn.Parameter(torch.randn(self.num_features, feat_emb_dim) * 0.1)
        if num_cat > 0:
            self.cat_val_emb = nn.Embedding(num_cat * (most_categories + 1), feat_emb_dim)
            shift = (torch.arange(num_cat, dtype=torch.long) * (most_categories + 1)).unsqueeze(0)
            self.register_buffer("cat_shift", shift, persistent=False)
        self.con_proj = nn.Linear(1, feat_emb_dim) if num_con > 0 else None
        self.pnp_mlp = nn.Sequential(
            nn.Linear(feat_emb_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.enc_head = nn.Linear(hidden_dim + self.num_features, 2 * latent_dim)

        self.dec_net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        if num_con > 0:
            self.dec_con_mu = nn.Linear(hidden_dim, num_con)
            self.dec_con_logvar = nn.Linear(hidden_dim, num_con)
        if num_cat > 0:
            self.dec_cat_logits = nn.Linear(hidden_dim, num_cat * (most_categories + 1))

        cls_in = 2 * num_con + num_cat * (most_categories + 2) + latent_dim
        self.cls_net = nn.Sequential(
            nn.Linear(cls_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def encode_z(self, x_std: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = len(x_std)
        val_toks = []
        if self.num_con > 0:
            xc = (x_std[:, :self.num_con] * mask[:, :self.num_con]).unsqueeze(-1)
            val_toks.append(self.con_proj(xc))
        if self.num_cat > 0:
            cat_idx = torch.clamp(x_std[:, self.num_con:].long() + 1, 0, self.most_categories)
            ec = self.cat_val_emb(cat_idx + self.cat_shift) * mask[:, self.num_con:].unsqueeze(-1)
            val_toks.append(ec)
        v_tok = torch.cat(val_toks, dim=1)
        id_tok = self.feat_id_emb.unsqueeze(0).expand(bsz, -1, -1)
        tok = self.pnp_mlp(torch.cat([id_tok, v_tok], dim=-1)) * mask.unsqueeze(-1)
        pooled = tok.sum(dim=1)
        stats = self.enc_head(torch.cat([pooled, mask], dim=-1))
        mu, logvar = stats.chunk(2, dim=-1)
        return mu, logvar.clamp(-6.0, 4.0)

    def _encode_cls_in(self, x_std: torch.Tensor, mask: torch.Tensor, mu_z: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.num_con > 0:
            mc = mask[:, :self.num_con]
            parts.extend([x_std[:, :self.num_con] * mc, mc])
        if self.num_cat > 0:
            mcat = mask[:, self.num_con:]
            c_idx = torch.clamp(x_std[:, self.num_con:].long() + 1, 0, self.most_categories)
            oh = F.one_hot(c_idx, num_classes=self.most_categories + 1).float() * mcat.unsqueeze(-1)
            parts.extend([oh.reshape(len(x_std), -1), mcat])
        parts.append(mu_z)
        return torch.cat(parts, dim=-1)

    def predict_logits(self, x_std: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mu_z, _ = self.encode_z(x_std, mask)
        return self.cls_net(self._encode_cls_in(x_std, mask, mu_z))

    def sample_imputations(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_net(z)
        parts = []
        if self.num_con > 0:
            mu_x = self.dec_con_mu(h)
            std_x = torch.exp(0.5 * self.dec_con_logvar(h).clamp(-4.0, 2.0))
            parts.append(mu_x + std_x * torch.randn_like(std_x))
        if self.num_cat > 0:
            lg_c = self.dec_cat_logits(h).view(*z.shape[:-1], self.num_cat, self.most_categories + 1)
            probs_c = F.softmax(lg_c, dim=-1)
            samp_c = torch.multinomial(probs_c.reshape(-1, self.most_categories + 1), 1).view(*z.shape[:-1], self.num_cat)
            parts.append((samp_c - 1).float())
        return torch.cat(parts, dim=-1)

    def elbo_and_cls_loss(self, x_std: torch.Tensor, y: torch.Tensor, m_sub: torch.Tensor, m_full: torch.Tensor) -> torch.Tensor:
        mu_z, logvar_z = self.encode_z(x_std, m_sub)
        z = mu_z + torch.exp(0.5 * logvar_z) * torch.randn_like(mu_z)
        kl_z = -0.5 * (1.0 + logvar_z - mu_z.pow(2) - logvar_z.exp()).sum(dim=-1).mean()

        h_dec = self.dec_net(z)
        rec_loss = torch.tensor(0.0, device=x_std.device)
        if self.num_con > 0:
            mc_f = m_full[:, :self.num_con]
            mu_x = self.dec_con_mu(h_dec)
            lv_x = self.dec_con_logvar(h_dec).clamp(-4.0, 3.0)
            nll_c = 0.5 * (((x_std[:, :self.num_con] - mu_x) ** 2) * torch.exp(-lv_x) + lv_x)
            rec_loss = rec_loss + (nll_c * mc_f).sum() / mc_f.sum().clamp_min(1.0)
        if self.num_cat > 0:
            mcat_f = m_full[:, self.num_con:]
            lg_c = self.dec_cat_logits(h_dec).view(len(x_std), self.num_cat, self.most_categories + 1)
            tgt_c = torch.clamp(x_std[:, self.num_con:].long() + 1, 0, self.most_categories)
            ce_c = F.cross_entropy(lg_c.reshape(-1, self.most_categories + 1), tgt_c.reshape(-1), reduction="none").view_as(mcat_f)
            rec_loss = rec_loss + (ce_c * mcat_f).sum() / mcat_f.sum().clamp_min(1.0)

        logits_sub = self.cls_net(self._encode_cls_in(x_std, m_sub, mu_z))
        mu_full, _ = self.encode_z(x_std, m_full)
        logits_full = self.cls_net(self._encode_cls_in(x_std, m_full, mu_full))
        cls_loss = F.cross_entropy(logits_sub, y) + 0.25 * F.cross_entropy(logits_full, y)
        return cls_loss + 0.25 * rec_loss + 0.02 * kl_z


class EDDICMIPolicy:
    """EDDI Generative CMI Acquisition Policy (Ma et al., ICML 2019)."""

    def __init__(self, pvae: PartialVAEClassifier, split: BenchmarkSplit, mc_samples: int = 12):
        self.pvae = pvae.eval()
        self.device = next(pvae.parameters()).device
        self.groups = split.groups
        self.num_groups = len(split.groups)
        self.num_features = split.num_con + split.num_cat
        self.costs = torch.tensor(split.costs, dtype=torch.float32, device=self.device)
        self.mc_samples = mc_samples
        self._step0_cache: torch.Tensor | None = None

    @torch.no_grad()
    def predict_proba(self, x_std: torch.Tensor, x_cdf: torch.Tensor, mask_feat: torch.Tensor) -> torch.Tensor:
        out = []
        for s in range(0, len(x_std), 2048):
            lg = self.pvae.predict_logits(x_std[s:s + 2048], mask_feat[s:s + 2048])
            out.append(F.softmax(lg, dim=-1))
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
        n_tot = len(x_std)
        elig = (1.0 - mask_group_acq) * mask_group_avail

        if torch.all(mask_feat == 0) and self._step0_cache is not None:
            s0 = self._step0_cache.unsqueeze(0).expand(n_tot, -1)
            sm = torch.where(elig > 0.5, s0, torch.full_like(s0, -1e9))
            return sm, sm.max(dim=1).values

        m_mc = self.mc_samples
        chunk = max(16, min(256, 8192 // max(1, m_mc * self.num_groups)))
        out_s = torch.empty((n_tot, self.num_groups), device=self.device)

        is_empty = bool(torch.all(mask_feat == 0).item())
        eff_n = 1 if is_empty else n_tot

        for start in range(0, eff_n, chunk):
            end = min(start + chunk, eff_n)
            xs, mf = x_std[start:end], mask_feat[start:end]
            b = len(xs)

            mu_z, lv_z = self.pvae.encode_z(xs, mf)
            eps = torch.randn((b, m_mc, self.pvae.latent_dim), device=self.device)
            z_mc = mu_z.unsqueeze(1) + torch.exp(0.5 * lv_z).unsqueeze(1) * eps
            x_imp = self.pvae.sample_imputations(z_mc)

            cmi_b = torch.zeros((b, self.num_groups), device=self.device)
            g_step = max(1, 32 // max(1, b // 64))
            for gs in range(0, self.num_groups, g_step):
                ge = min(gs + g_step, self.num_groups)
                gc = ge - gs
                x_cand = xs[:, None, None, :].expand(b, m_mc, gc, self.num_features).clone()
                m_cand = mf[:, None, None, :].expand(b, m_mc, gc, self.num_features).clone()
                for off, gi in enumerate(range(gs, ge)):
                    cols = self.groups[gi]
                    x_cand[:, :, off, cols] = x_imp[:, :, cols]
                    m_cand[:, :, off, cols] = 1.0
                lg_c = self.pvae.predict_logits(
                    x_cand.reshape(b * m_mc * gc, self.num_features),
                    m_cand.reshape(b * m_mc * gc, self.num_features),
                )
                pr_c = F.softmax(lg_c, dim=-1).view(b, m_mc, gc, -1)
                p_bar = pr_c.mean(dim=1, keepdim=True)
                kl_m = (pr_c * (torch.log(pr_c.clamp_min(1e-12)) - torch.log(p_bar.clamp_min(1e-12)))).sum(dim=-1)
                cmi_b[:, gs:ge] = kl_m.mean(dim=1) / self.costs[gs:ge].unsqueeze(0)

            out_s[start:end] = cmi_b

        if is_empty:
            v0 = out_s[0].clone()
            self._step0_cache = v0
            out_s = v0.unsqueeze(0).expand(n_tot, -1)

        sm = torch.where(elig > 0.5, out_s, torch.full_like(out_s, -1e9))
        return sm, sm.max(dim=1).values


def fit_eddi_cmi(split: BenchmarkSplit, seed: int, device: torch.device, epochs: int = 55) -> EDDICMIPolicy:
    torch.manual_seed(seed + 404)
    np.random.seed(seed + 404)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 404)

    x_tr, y_tr, m_tr = split.X_train_std.to(device), split.y_train.to(device), split.M_train.to(device)
    mg_av_tr = compute_group_avail(m_tr, split.groups)
    n_tr, n_feat = x_tr.shape
    n_groups = len(split.groups)

    x_va, m_va = split.X_val_std.to(device), split.M_val.to(device)

    pvae = PartialVAEClassifier(
        num_con=split.num_con,
        num_cat=split.num_cat,
        most_categories=split.most_categories,
        out_dim=split.out_dim,
    ).to(device)

    bsz = 128 if n_tr < 5000 else 256
    opt = torch.optim.AdamW(pvae.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    gm_half_va = (torch.rand((len(x_va), n_groups), generator=torch.Generator().manual_seed(seed + 19)) < 0.35).float().to(device) * compute_group_avail(m_va, split.groups)
    m_half_va = groups_to_feat_mask(gm_half_va, split.groups, n_feat) * m_va

    best_sc = -1e9
    best_st = {k: v.detach().cpu().clone() for k, v in pvae.state_dict().items()}
    patience = 16

    pol = EDDICMIPolicy(pvae, split, mc_samples=12)
    for ep in range(1, epochs + 1):
        pvae.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bsz):
            idx = perm[s:s + bsz]
            if len(idx) < 4:
                continue
            xs, y, md, gav = x_tr[idx], y_tr[idx], m_tr[idx], mg_av_tr[idx]
            gm = _sample_random_group_masks(len(idx), n_groups, split.max_budget, gav, device)
            msub = groups_to_feat_mask(gm, split.groups, n_feat) * md
            loss = pvae.elbo_and_cls_loss(xs, y, msub, md)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pvae.parameters(), 5.0)
            opt.step()
        sched.step()

        if ep % 2 == 0 or ep == epochs:
            pvae.eval()
            sc_f = eval_metric(pol.predict_proba(x_va, x_va, m_va), split.y_val, split.metric)
            sc_h = eval_metric(pol.predict_proba(x_va, x_va, m_half_va), split.y_val, split.metric)
            sc = 0.5 * (sc_f + sc_h)
            if sc > best_sc + 1e-5:
                best_sc = sc
                best_st = {k: v.detach().cpu().clone() for k, v in pvae.state_dict().items()}
                patience = 16
            else:
                patience -= 2
                if patience <= 0:
                    break

    pvae.load_state_dict(best_st)
    pvae.eval()
    pol._step0_cache = None
    return pol


class LIBRASamePredPolicy:
    """Runs LIBRA's Exact Functional Influence + Trapezoidal Bellman Net on frozen FixedMLP."""

    def __init__(self, base_fixed: OfficialBaselinePolicy, policy_net: LIBRAPolicyNet, split: BenchmarkSplit):
        self.base = base_fixed
        self.model: FixedMLP = base_fixed.model.eval()
        self.policy_net = policy_net.eval()
        self.device = self.model.device
        self.groups = split.groups
        self.num_groups = len(split.groups)
        self.max_budget = split.max_budget

    @torch.no_grad()
    def predict_proba(self, x_std: torch.Tensor, x_cdf: torch.Tensor, mask_feat: torch.Tensor) -> torch.Tensor:
        return self.base.predict_proba(x_std, x_cdf, mask_feat)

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
        n_tot = len(x_std)
        k_eff = min(max(1, int(rem_steps)), self.max_budget)

        if bool(self.policy_net.has_q0_table.item()) and torch.all(mask_feat == 0):
            elig = (1.0 - mask_group_acq) * mask_group_avail
            vec_q = self.policy_net.u1_0_vec if k_eff == 1 else self.policy_net.q0_table[k_eff]
            s_all = vec_q.unsqueeze(0).expand(n_tot, -1)
            sm = torch.where(elig > 0.5, s_all, torch.full_like(s_all, -1e9))
            best_g = sm.argmax(dim=1, keepdim=True)
            u1_all = self.policy_net.u1_0_vec.unsqueeze(0).expand(n_tot, -1)
            u1_el = torch.where(elig > 0.5, u1_all, torch.full_like(u1_all, -1e9))
            return sm, torch.gather(u1_el, 1, best_g).squeeze(1)

        out_s = torch.empty((n_tot, self.num_groups), device=self.device)
        out_b = torch.empty(n_tot, device=self.device)
        for s in range(0, n_tot, chunk_size):
            e = min(s + chunk_size, n_tot)
            xs, mf = x_std[s:e], mask_feat[s:e]
            mg_acq, mg_av = mask_group_acq[s:e], mask_group_avail[s:e]

            inp = self.model.input_layer(xs, mf)
            probs = F.softmax(self.model.predictor(inp), dim=-1)
            u1, qk = self.policy_net(inp, inp[:, :0], probs, mg_acq, rem_steps=k_eff)
            elig = (1.0 - mg_acq) * mg_av
            ch = u1 if k_eff == 1 else qk
            sm = torch.where(elig > 0.5, ch, torch.full_like(ch, -1e9))
            out_s[s:e] = sm
            best_g = sm.argmax(dim=1, keepdim=True)
            u1_el = torch.where(elig > 0.5, u1, torch.full_like(u1, -1e9))
            out_b[s:e] = torch.gather(u1_el, 1, best_g).squeeze(1)
        return out_s, out_b


def fit_libra_same_pred_v11(
    base_fixed: OfficialBaselinePolicy,
    split: BenchmarkSplit,
    seed: int,
    double_q: bool = True,
    epochs_q: int = 32,
) -> LIBRASamePredPolicy:
    """Scale-aligned + Double-Q LIBRA Stage-2 PolicyNet trained directly on frozen FixedMLP."""
    device = base_fixed.model.device
    fmodel: FixedMLP = base_fixed.model.eval()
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
                va_auc = float(sk_auc(np.arange(split.max_budget + 1), np.asarray(cv)) / max(1, split.max_budget))
                if va_auc > best_sc + 1e-5:
                    best_sc = va_auc
                    best_st = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}

    policy_net.load_state_dict(best_st)
    policy_net.eval()
    return pol


__all__ = [
    "AACOkNNPolicy",
    "EDDICMIPolicy",
    "LIBRASamePredPolicy",
    "OfficialBaselinePolicy",
    "fit_eddi_cmi",
    "fit_libra_same_pred_v11",
    "fit_official_dime",
    "fit_official_fixed_mlp",
    "fit_official_gdfs",
    "fit_official_sefa",
]
