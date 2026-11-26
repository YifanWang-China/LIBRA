"""Official SOTA baselines & same-predictor ablation wrappers for Experiment 100.

Wraps the exact official implementations & published Table 17 configs from SEFA (ICML 2025,
https://arxiv.org/abs/2508.01957):
  - SEFA        (ICML 2025: stochastic feature-wise encoder + normalized latent gradient sensitivity)
  - DIME        (ICLR 2024: discriminative conditional mutual information value network)
  - GDFS        (ICML 2023: Concrete/Gumbel-Softmax greedy dynamic feature selection)
  - FixedMLP    (Global greedy static order + Uncertainty/Entropy recipient triage for shared quota)
  - AACO_kNN    (ICML 2024 paradigm: uniform Euclidean observed-feature k-NN 1-step oracle on FixedMLP)
  - SCOPE_SamePred (Pure policy ablation: SCOPE's Deconfounded Fisher sensitivity + 2-step Bellman +
                    Total Sobol Horizon + EB shrinkage operating on the EXACT same FixedMLP checkpoint!)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import auc as sk_auc
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from datasets100 import BenchmarkSplit, SEFA_REPO
from libra105 import eval_metric

if str(SEFA_REPO) not in sys.path:
    sys.path.insert(0, str(SEFA_REPO))

try:
    from models.constants import cooldown, log_eps, lr_factor, min_lr  # noqa: E402
    from models.dime import DIME  # noqa: E402
    from models.fixed_mlp import FixedMLP  # noqa: E402
    from models.gdfs import GDFS  # noqa: E402
    from models.sefa import SEFA  # noqa: E402
except ImportError:
    cooldown, log_eps, lr_factor, min_lr = 5, 1e-8, 0.5, 1e-6
    DIME = FixedMLP = GDFS = SEFA = None


def _load_sefa_table17_config(model_dir: str, config_num: int, split: BenchmarkSplit) -> dict:
    cfg_path = SEFA_REPO / "experiments" / "hyperparameters" / "configs" / model_dir / f"config{config_num}.json"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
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


def groups_to_feat_mask(group_mask: torch.Tensor, groups: tuple[tuple[int, ...], ...], num_features: int) -> torch.Tensor:
    if len(groups) == num_features and all(len(g) == 1 and g[0] == i for i, g in enumerate(groups)):
        return group_mask.clone()
    out = torch.zeros((len(group_mask), num_features), dtype=group_mask.dtype, device=group_mask.device)
    for gi, cols in enumerate(groups):
        out[:, cols] = group_mask[:, gi:gi + 1]
    return out


def compute_group_avail(m_feat: torch.Tensor, groups: tuple[tuple[int, ...], ...]) -> torch.Tensor:
    if len(groups) == m_feat.shape[1] and all(len(g) == 1 and g[0] == i for i, g in enumerate(groups)):
        return m_feat.clone()
    out = torch.zeros((len(m_feat), len(groups)), dtype=m_feat.dtype, device=m_feat.device)
    for gi, cols in enumerate(groups):
        out[:, gi] = (m_feat[:, cols].max(dim=1).values > 0.5).float()
    return out


class OfficialBaselinePolicy:
    """Unified adapter around official SEFA / DIME / GDFS / FixedMLP models supporting grouped actions."""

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
    x_s = split.X_val_std.to(device)
    x_c = split.X_val_cdf.to(device)
    m_d = split.M_val.to(device)
    m_av = compute_group_avail(m_d, split.groups)
    mg = torch.zeros((len(x_s), len(split.groups)), device=device)
    mf = torch.zeros_like(m_d)
    vals = [eval_metric(policy.predict_proba(x_s, x_c, mf), split.y_val, split.metric)]
    for step in range(split.max_budget):
        sc, _ = policy.score_groups(x_s, x_c, mf, mg, m_av, rem_steps=split.max_budget - step)
        pick = sc.argmax(dim=1)
        mg.scatter_(1, pick.unsqueeze(1), 1.0)
        mf = groups_to_feat_mask(mg, split.groups, mf.shape[1]) * m_d
        vals.append(eval_metric(policy.predict_proba(x_s, x_c, mf), split.y_val, split.metric))
    return float(sk_auc(np.arange(split.max_budget + 1), np.asarray(vals)) / split.max_budget)


def fit_official_sefa(split: BenchmarkSplit, seed: int, device: torch.device, save_dir: Path) -> OfficialBaselinePolicy:
    save_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    cfg = _load_sefa_table17_config("sefa", split.sefa_config_num, split)
    model = SEFA(cfg).to(device)
    pol = OfficialBaselinePolicy("sefa", model, split, use_cdf=True)

    x_tr = split.X_train_cdf.to(device)
    y_tr = split.y_train.to(device)
    m_tr = split.M_train.to(device)
    n_tr = len(x_tr)
    bsz = cfg["batchsize"]

    opt = Adam(model.parameters(), lr=cfg["lr"])
    sched = ReduceLROnPlateau(opt, mode="max", factor=lr_factor, cooldown=cooldown, min_lr=min_lr, patience=cfg["patience"])
    best_score = -1e9
    best_state = None
    stale = 0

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
    torch.save(best_state, save_dir / "sefa_best.pt")
    return pol


def fit_official_fixed_mlp(split: BenchmarkSplit, seed: int, device: torch.device, save_dir: Path) -> OfficialBaselinePolicy:
    save_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    cfg = _load_sefa_table17_config("fixed_mlp", split.fixed_config_num, split)
    model = FixedMLP(cfg).to(device)
    pol = OfficialBaselinePolicy("fixed_mlp", model, split, use_cdf=False)

    x_tr = split.X_train_std.to(device)
    y_tr = split.y_train.to(device)
    m_tr = split.M_train.to(device)
    n_tr = len(x_tr)
    bsz = cfg["batchsize"]

    x_va = split.X_val_std.to(device)
    m_va = split.M_val.to(device)

    opt = Adam(model.parameters(), lr=cfg["lr"])
    sched = ReduceLROnPlateau(opt, mode="max", factor=lr_factor, cooldown=cooldown, min_lr=min_lr, patience=cfg["patience"])
    best_val = -1e9
    best_state = None
    stale = 0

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
    x_tr_s = x_tr[:n_sub]
    m_tr_s = m_tr[:n_sub]
    y_tr_s = split.y_train[:n_sub]

    rem_groups = list(range(len(split.groups)))
    chosen_groups: list[int] = []
    n_steps_greedy = min(len(split.groups), split.max_budget + 2)
    with torch.no_grad():
        for _ in range(n_steps_greedy):
            if len(rem_groups) <= 1:
                break
            best_g = rem_groups[0]
            best_m = -1e9
            for g in rem_groups:
                gm = torch.zeros((n_sub, len(split.groups)), device=device)
                gm[:, chosen_groups + [g]] = 1.0
                mf = groups_to_feat_mask(gm, split.groups, model.num_features) * m_tr_s
                sc = eval_metric(pol.predict_proba(x_tr_s, x_tr_s, mf), y_tr_s, split.metric)
                if sc > best_m:
                    best_m = sc
                    best_g = g
            chosen_groups.append(best_g)
            rem_groups.remove(best_g)
    chosen_groups.extend(rem_groups)

    g_order = torch.zeros(len(split.groups), dtype=torch.float32, device=device)
    for rank, gi in enumerate(chosen_groups):
        g_order[gi] = float(len(split.groups) - rank)
    pol.group_order_scores = g_order
    torch.save({"state": best_state, "group_order_scores": g_order.cpu()}, save_dir / "fixed_mlp_best.pt")
    return pol


def fit_official_dime(split: BenchmarkSplit, seed: int, device: torch.device, save_dir: Path) -> OfficialBaselinePolicy:
    save_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    cfg = _load_sefa_table17_config("dime", split.dime_config_num, split)
    model = DIME(cfg).to(device)
    pol = OfficialBaselinePolicy("dime", model, split, use_cdf=False)

    x_tr = split.X_train_std.to(device)
    y_tr = split.y_train.to(device)
    m_tr = split.M_train.to(device)
    n_tr = len(x_tr)
    bsz = cfg["batchsize"]

    x_va = split.X_val_std.to(device)
    m_va = split.M_val.to(device)

    opt = Adam(model.parameters(), lr=cfg["pretrain_lr"])
    sched = ReduceLROnPlateau(opt, mode="max", factor=lr_factor, cooldown=cooldown, min_lr=min_lr, patience=cfg["patience"])
    best_pre_state = None
    best_pre = -1e9
    stale = 0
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
    torch.save(best_auc_state, save_dir / "dime_best.pt")
    return pol


def fit_official_gdfs(split: BenchmarkSplit, seed: int, device: torch.device, save_dir: Path) -> OfficialBaselinePolicy:
    from torch.distributions import RelaxedOneHotCategorical

    save_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    cfg = _load_sefa_table17_config("gdfs", split.gdfs_config_num, split)
    model = GDFS(cfg).to(device)
    pol = OfficialBaselinePolicy("gdfs", model, split, use_cdf=False)

    x_tr = split.X_train_std.to(device)
    y_tr = split.y_train.to(device)
    m_tr = split.M_train.to(device)
    n_tr = len(x_tr)
    bsz = cfg["batchsize"]

    x_va = split.X_val_std.to(device)
    m_va = split.M_val.to(device)

    opt = Adam(model.parameters(), lr=cfg["pretrain_lr"])
    best_pre_state = None
    best_pre = -1e9
    stale = 0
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

    best_auc_state = best_pre_state
    best_hard_auc = -1e9
    temp_prog = cfg["temp_initial"] * np.geomspace(1.0, 0.1, 5)
    n_g = len(split.groups)
    is_grouped = n_g != model.num_features

    for temp in temp_prog:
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
    torch.save(best_auc_state, save_dir / "gdfs_best.pt")
    return pol


class SamePredictorCounterfactualPolicy:
    """Runs EITHER AACO_kNN (uniform Euclidean 1-step) OR SCOPE_SamePred (Deconfounded Fisher +
    2-Step Bellman + Total Sobol Horizon + EB Shrinkage) on the EXACT same FixedMLP checkpoint!
    """

    def __init__(
        self,
        base_fixed: OfficialBaselinePolicy,
        split: BenchmarkSplit,
        mode: str = "scope_same_pred",
        seed: int = 0,
        max_ref: int = 1536,
        k_neighbors: int = 40,
    ):
        assert mode in ("aaco_knn", "scope_same_pred")
        self.base = base_fixed
        self.model: FixedMLP = base_fixed.model.eval()
        self.device = self.model.device
        self.mode = mode
        self.groups = split.groups
        self.num_groups = len(split.groups)
        self.num_con = split.num_con
        self.num_cat = split.num_cat
        self.num_features = split.num_con + split.num_cat
        self.metric = split.metric
        self.costs = torch.tensor(split.costs, dtype=torch.float32, device=self.device)
        self.k_neighbors = k_neighbors
        self.k_anchors = 6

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
        self.has_natural_missing = bool((self.M_ref < 0.99).any().item())

        self.R_feat = self._encode_dist_features(self.X_ref, self.M_ref)
        self.R_sq = (self.R_feat ** 2).sum(dim=-1)

        y_sub = y_np[ref_idx]
        anc = [int(np.flatnonzero(y_sub == classes[i % len(classes)])[(i // len(classes)) % np.sum(y_sub == classes[i % len(classes)])])
               for i in range(self.k_anchors)]
        self.anchor_idx = torch.tensor(anc, dtype=torch.long, device=self.device)

        # Precompute L_loo_ref [N_ref, G] on FixedMLP once at init!
        self.L_loo_ref = torch.zeros((self.n_ref, self.num_groups), device=self.device)
        if self.mode == "scope_same_pred":
            with torch.no_grad():
                p_full = self.model.predict(self.X_ref, self.M_ref)
                for gi, cols in enumerate(self.groups):
                    mm = self.M_ref.clone()
                    mm[:, cols] = 0.0
                    pm = self.model.predict(self.X_ref, mm)
                    self.L_loo_ref[:, gi] = self._bregman(p_full, pm) * self.M_ref_group[:, gi]

        self._step0_cache: dict[int, torch.Tensor] = {}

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

    def _bregman(self, p_k: torch.Tensor, p_bar: torch.Tensor) -> torch.Tensor:
        kl = (p_k * (torch.log(p_k.clamp_min(1e-12)) - torch.log(p_bar.clamp_min(1e-12)))).sum(dim=-1).clamp_min(0.0)
        if self.mode == "aaco_knn":
            return kl
        if self.metric == "accuracy":
            yh = p_bar.argmax(dim=-1, keepdim=True)
            p_yh = torch.gather(p_k, dim=-1, index=yh.expand(*p_k.shape[:-1], 1)).squeeze(-1)
            return (p_k.max(dim=-1).values - p_yh).clamp_min(0.0) + 0.15 * kl
        return 0.5 * ((p_k - p_bar) ** 2).sum(dim=-1) + 0.20 * kl

    def _fisher_feat_weights(self, x: torch.Tensor, mf: torch.Tensor) -> torch.Tensor:
        obs_cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        if self.mode == "aaco_knn":
            return mf / obs_cnt
        with torch.enable_grad():
            inp = self.model.input_layer(x, mf).detach().requires_grad_(True)
            logits = self.model.predictor(inp)
            probs = F.softmax(logits, dim=-1)
            logp = F.log_softmax(logits, dim=-1)
            top2 = probs.topk(min(2, self.model.out_dim), dim=-1).indices
            margin = (logp.gather(1, top2[:, :1]) - logp.gather(1, top2[:, 1:2])).sum()
            g_inp = torch.autograd.grad(margin, inp, create_graph=False)[0]
        with torch.no_grad():
            parts = []
            if self.num_con > 0:
                gc = g_inp[:, :2 * self.num_con].view(len(x), self.num_con, 2).norm(dim=-1)
                parts.append(gc)
            if self.num_cat > 0:
                cat_w = (self.model.in_dim - 2 * self.num_con) // self.num_cat
                gcat = g_inp[:, 2 * self.num_con:].view(len(x), self.num_cat, cat_w).norm(dim=-1)
                parts.append(gcat)
            sens = torch.cat(parts, dim=1) * mf
            s_sum = sens.sum(dim=1, keepdim=True)
            return torch.where(s_sum > 1e-8, 0.85 * (sens / s_sum.clamp_min(1e-8)) + 0.15 * (mf / obs_cnt), mf / obs_cnt)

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
    def _score_empty(self, rem_steps: int) -> torch.Tensor:
        h_key = min(rem_steps, 4) if self.mode == "scope_same_pred" else 0
        if h_key in self._step0_cache:
            return self._step0_cache[h_key]

        k0 = min(self.n_ref, 128)
        idx = torch.linspace(0, self.n_ref - 1, steps=k0, device=self.device).long()
        x0 = torch.zeros((1, self.num_features), device=self.device)
        m0 = torch.zeros((1, self.num_features), device=self.device)
        p1 = self._eval_candidates_1step(x0, m0, idx.unsqueeze(0)).squeeze(0)
        mav = self.M_ref_group[idx]
        n_obs = mav.sum(dim=0).clamp_min(1.0)
        wk = mav / n_obs.unsqueeze(0)
        pbar = (wk.unsqueeze(-1) * p1).sum(dim=0, keepdim=True)
        v1_cond = (wk * self._bregman(p1, pbar)).sum(dim=0)

        if self.mode == "aaco_knn":
            tot = v1_cond / self.costs
            self._step0_cache[h_key] = tot
            return tot

        pi_g = mav.mean(dim=0)
        bessel = ((n_obs - 1.0).clamp_min(0.0)) / (n_obs + 2.0)
        prop = pi_g if self.has_natural_missing else torch.ones_like(pi_g)
        v1 = v1_cond * bessel * prop
        t_loo = self.L_loo_ref[idx].mean(dim=0)
        beta_hor = 0.0 if rem_steps <= 1 else min(1.25, 0.35 * float(rem_steps - 1))

        dv2 = torch.zeros_like(v1)
        if rem_steps >= 2 and self.num_groups > 1:
            k2 = min(k0, 48)
            idx2 = idx[:k2]
            mav2 = self.M_ref_group[idx2]
            r_cap = min(12, self.num_groups)
            top_r = ((v1 + 0.45 * t_loo) / self.costs).topk(r_cap).indices
            tri_a, tri_b = torch.triu_indices(r_cap, r_cap, offset=1, device=self.device)
            n_p = len(tri_a)
            x_pair = torch.zeros((k2, n_p, self.num_features), device=self.device)
            m_pair = torch.zeros((k2, n_p, self.num_features), device=self.device)
            xr2, mr2 = self.X_ref[idx2], self.M_ref[idx2]
            for pi in range(n_p):
                c1 = self.groups[int(top_r[tri_a[pi]].item())]
                c2 = self.groups[int(top_r[tri_b[pi]].item())]
                x_pair[:, pi, c1] = xr2[:, c1]
                m_pair[:, pi, c1] = mr2[:, c1]
                x_pair[:, pi, c2] = xr2[:, c2]
                m_pair[:, pi, c2] = mr2[:, c2]
            p_pair = self.model.predict(x_pair.view(-1, self.num_features), m_pair.view(-1, self.num_features)).view(k2, n_p, -1)
            p_rr = p1[:k2, top_r, :].unsqueeze(2).repeat(1, 1, r_cap, 1)
            p_rr[:, tri_a, tri_b, :] = p_pair
            p_rr[:, tri_b, tri_a, :] = p_pair

            u1_r = (v1 / self.costs)[top_r]
            cost_r = self.costs[top_r]
            mr_sub = mav2[:, top_r]  # [K2, R]
            prop_r = mr_sub.mean(dim=0) if self.has_natural_missing else torch.ones(r_cap, device=self.device)
            for ri in range(r_cap):
                m_g1 = mr_sub[:, ri]
                if m_g1.sum() < 5:
                    continue
                cols_i = self.groups[int(top_r[ri].item())]
                gi_feat = self.R_feat[idx2][:, cols_i, :].reshape(k2, -1)
                d2 = torch.cdist(gi_feat, gi_feat) ** 2
                valid_p = (m_g1.unsqueeze(1) * m_g1.unsqueeze(0)) > 0.5
                pos = d2[(d2 > 0) & valid_p]
                bw = torch.quantile(pos, 0.25).clamp_min(1e-3) if pos.numel() > 0 else torch.tensor(1.0, device=self.device)
                lw = torch.where(m_g1.unsqueeze(0) > 0.5, -d2 / bw, torch.full_like(d2, -1e9))
                wc = F.softmax(lw, dim=1)
                pri = p_rr[:, ri, :, :]
                wmkr = wc.unsqueeze(-1) * mr_sub.unsqueeze(0)
                wmkr_n = wmkr / wmkr.sum(dim=1, keepdim=True).clamp_min(1e-8)
                pc_bar = (wmkr_n.unsqueeze(-1) * pri.unsqueeze(0)).sum(dim=1)
                dmkr = self._bregman(pri.unsqueeze(0).expand(k2, -1, -1, -1), pc_bar.unsqueeze(1))
                v_cond = (wmkr_n * dmkr).sum(dim=1) * (prop_r / cost_r).unsqueeze(0)
                v_cond[:, ri] = -1e9
                u1_o = u1_r.clone()
                u1_o[ri] = -1e9
                wm = m_g1 / m_g1.sum()
                dv2[top_r[ri]] = ((wm * v_cond.max(dim=1).values).sum() - u1_o.max()).clamp_min(0.0) * prop_r[ri]

        sobol_surplus = ((t_loo - v1).clamp_min(0.0)) / self.costs
        tot = (v1 / self.costs) + beta_hor * torch.maximum(dv2, sobol_surplus)
        self._step0_cache[h_key] = tot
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
            s0 = self._score_empty(rem_steps).unsqueeze(0).expand(n_tot, -1).clone()
            elig = (1.0 - mask_group_acq) * mask_group_avail
            sm = torch.where(elig > 0.5, s0, torch.full_like(s0, -1e9))
            return sm, sm.max(dim=1).values

        out_s = torch.empty((n_tot, self.num_groups), device=self.device)
        out_b = torch.empty(n_tot, device=self.device)
        beta_hor = 0.0 if rem_steps <= 1 else min(1.25, 0.35 * float(rem_steps - 1))

        for start in range(0, n_tot, chunk_size):
            end = min(start + chunk_size, n_tot)
            xq = x_std[start:end]
            mf = mask_feat[start:end]
            mg_acq = mask_group_acq[start:end]
            mg_av = mask_group_avail[start:end]
            bsz = len(xq)

            wf = self._fisher_feat_weights(xq, mf)
            qf = self._encode_dist_features(xq, mf)
            q_sq = (wf * (qf ** 2).sum(dim=-1)).sum(dim=-1, keepdim=True)
            r_sq = wf @ self.R_sq.T
            cross = (wf.unsqueeze(-1) * qf).reshape(bsz, -1) @ self.R_feat.reshape(self.n_ref, -1).T
            dist2 = (q_sq + r_sq - 2.0 * cross).clamp_min(0.0)
            if self.mode == "scope_same_pred" and self.has_natural_missing:
                dist2 = dist2 + (wf @ (1.0 - self.M_ref).T) * 2.5

            knn_d2, knn_idx = dist2.topk(self.k_neighbors, dim=1, largest=False)
            if self.mode == "aaco_knn":
                all_idx = knn_idx
                w_tot = torch.full_like(knn_d2, 1.0 / self.k_neighbors)
            else:
                tau = knn_d2[:, :max(4, self.k_neighbors // 2)].median(dim=1, keepdim=True).values.clamp_min(1e-3)
                w_knn = F.softmax(-knn_d2 / tau, dim=1)
                n_eff = 1.0 / (w_knn ** 2).sum(dim=1, keepdim=True).clamp_min(1e-6)
                anc_idx = self.anchor_idx.unsqueeze(0).expand(bsz, -1)
                all_idx = torch.cat([knn_idx, anc_idx], dim=1)
                alpha_eb = 1.5 / (n_eff + 1.5)
                w_anc = torch.full((bsz, self.k_anchors), 1.0 / self.k_anchors, device=self.device)
                w_tot = torch.cat([(1.0 - alpha_eb) * w_knn, alpha_eb * w_anc], dim=1)

            p_1step = self._eval_candidates_1step(xq, mf, all_idx)
            m_rg = self.M_ref_group[all_idx]
            w_eff = w_tot.unsqueeze(-1) * m_rg
            pi_bg = w_eff.sum(dim=1)
            w_norm = w_eff / pi_bg.unsqueeze(1).clamp_min(1e-8)

            p_bar = (w_norm.unsqueeze(-1) * p_1step).sum(dim=1, keepdim=True)
            dk = self._bregman(p_1step, p_bar)
            v1_cond = (w_norm * dk).sum(dim=1)
            elig = (1.0 - mg_acq) * mg_av

            if self.mode == "aaco_knn":
                raw_u = v1_cond / self.costs.unsqueeze(0)
                sm = torch.where(elig > 0.5, raw_u, torch.full_like(raw_u, -1e9))
                out_s[start:end] = sm
                out_b[start:end] = sm.max(dim=1).values
                continue

            n_eff_bg = (pi_bg ** 2) / (w_eff ** 2).sum(dim=1).clamp_min(1e-12)
            bessel_bg = ((n_eff_bg - 1.0).clamp_min(0.0)) / (n_eff_bg + 2.0)
            prop_bg = pi_bg if self.has_natural_missing else torch.ones_like(pi_bg)
            v1 = v1_cond * bessel_bg * prop_bg
            t_loo = (w_tot.unsqueeze(-1) * self.L_loo_ref[all_idx]).sum(dim=1)

            dv2 = torch.zeros_like(v1)
            obs_g = mg_acq.sum(dim=1)
            need_2 = (rem_steps >= 2) & (obs_g <= 2) & (elig.sum(dim=1) >= 2)
            if need_2.any():
                b_sub = torch.nonzero(need_2, as_tuple=False).squeeze(1)
                bs_len = len(b_sub)
                r_cap = min(7, self.num_groups)
                k2 = min(8, self.k_neighbors)
                idx_k2 = knn_idx[b_sub, :k2]
                w_k2 = w_knn[b_sub, :k2]
                w_k2 = w_k2 / w_k2.sum(dim=1, keepdim=True).clamp_min(1e-8)

                nom = torch.where(elig[b_sub] > 0.5, (v1[b_sub] + 0.45 * t_loo[b_sub]) / self.costs.unsqueeze(0), torch.full_like(v1[b_sub], -1e9))
                top_r_idx = nom.topk(r_cap, dim=1).indices

                tri_a, tri_b = torch.triu_indices(r_cap, r_cap, offset=1, device=self.device)
                n_p = len(tri_a)
                x_p2 = xq[b_sub, None, None, :].expand(bs_len, k2, n_p, self.num_features).clone()
                m_p2 = mf[b_sub, None, None, :].expand(bs_len, k2, n_p, self.num_features).clone()
                xr_k2, mr_k2 = self.X_ref[idx_k2], self.M_ref[idx_k2]
                mrg_k2 = self.M_ref_group[idx_k2]
                mr_sub = torch.gather(mrg_k2, 2, top_r_idx[:, None, :].expand(bs_len, k2, r_cap))

                if self.num_groups == self.num_features and all(len(g) == 1 and g[0] == i for i, g in enumerate(self.groups)):
                    fa = top_r_idx[:, tri_a]
                    fb = top_r_idx[:, tri_b]
                    fa_e = fa[:, None, :, None].expand(bs_len, k2, n_p, 1)
                    fb_e = fb[:, None, :, None].expand(bs_len, k2, n_p, 1)
                    va = torch.gather(xr_k2, 2, fa[:, None, :].expand(bs_len, k2, n_p)).unsqueeze(-1)
                    vb = torch.gather(xr_k2, 2, fb[:, None, :].expand(bs_len, k2, n_p)).unsqueeze(-1)
                    ma = torch.gather(mr_k2, 2, fa[:, None, :].expand(bs_len, k2, n_p)).unsqueeze(-1)
                    mb = torch.gather(mr_k2, 2, fb[:, None, :].expand(bs_len, k2, n_p)).unsqueeze(-1)
                    x_p2.scatter_(3, fa_e, va)
                    x_p2.scatter_(3, fb_e, vb)
                    m_p2.scatter_(3, fa_e, ma)
                    m_p2.scatter_(3, fb_e, mb)
                else:
                    for bi in range(bs_len):
                        for pi in range(n_p):
                            c1 = self.groups[int(top_r_idx[bi, tri_a[pi]].item())]
                            c2 = self.groups[int(top_r_idx[bi, tri_b[pi]].item())]
                            x_p2[bi, :, pi, c1] = xr_k2[bi, :, c1]
                            m_p2[bi, :, pi, c1] = torch.maximum(m_p2[bi, :, pi, c1], mr_k2[bi, :, c1])
                            x_p2[bi, :, pi, c2] = xr_k2[bi, :, c2]
                            m_p2[bi, :, pi, c2] = torch.maximum(m_p2[bi, :, pi, c2], mr_k2[bi, :, c2])

                p_p2 = self.model.predict(x_p2.reshape(-1, self.num_features), m_p2.reshape(-1, self.num_features)).view(bs_len, k2, n_p, -1)
                c_dim = self.model.out_dim
                p_1r = torch.gather(p_1step[b_sub, :k2], 2, top_r_idx[:, None, :, None].expand(bs_len, k2, r_cap, c_dim))
                p_rr = p_1r.unsqueeze(3).repeat(1, 1, 1, r_cap, 1)
                p_rr[:, :, tri_a, tri_b, :] = p_p2
                p_rr[:, :, tri_b, tri_a, :] = p_p2

                u1_all = v1[b_sub] / self.costs.unsqueeze(0)
                u1_r = torch.gather(u1_all, 1, top_r_idx)
                cost_r = self.costs[top_r_idx]
                elig_r = torch.gather(elig[b_sub], 1, top_r_idx)
                pi_r = torch.gather(prop_bg[b_sub], 1, top_r_idx)
                syn_r = torch.zeros((bs_len, r_cap), device=self.device)
                rf_k2 = self.R_feat[idx_k2]
                for ri in range(r_cap):
                    m_ri = mr_sub[:, :, ri]
                    if self.num_groups == self.num_features:
                        tri_f = torch.gather(rf_k2.transpose(1, 2), 1, top_r_idx[:, ri:ri + 1, None, None].expand(bs_len, 1, k2, rf_k2.shape[-1])).squeeze(1)
                    else:
                        tri_f = torch.stack([rf_k2[bi, :, self.groups[int(top_r_idx[bi, ri].item())], :].mean(dim=1) for bi in range(bs_len)], dim=0)
                    d2_mm = torch.cdist(tri_f, tri_f) ** 2
                    bw = d2_mm.mean(dim=(1, 2), keepdim=True).clamp_min(1e-3) * 0.5
                    wc = F.softmax(-d2_mm / bw, dim=2) * (w_k2 * m_ri).unsqueeze(1)
                    wc_n = wc / wc.sum(dim=2, keepdim=True).clamp_min(1e-8)
                    pri = p_rr[:, :, ri, :, :]
                    wmkr = wc_n.unsqueeze(-1) * mr_sub.unsqueeze(1)
                    wmkr_n = wmkr / wmkr.sum(dim=2, keepdim=True).clamp_min(1e-8)
                    pc_bar = (wmkr_n.unsqueeze(-1) * pri.unsqueeze(1)).sum(dim=2)
                    dmkr = self._bregman(pri.unsqueeze(1).expand(-1, k2, -1, -1, -1), pc_bar.unsqueeze(2))
                    v_cond = (wmkr_n * dmkr).sum(dim=2) * (pi_r / cost_r).unsqueeze(1)
                    v_cond = torch.where(elig_r.unsqueeze(1) > 0.5, v_cond, torch.full_like(v_cond, -1e9))
                    v_cond[:, :, ri] = -1e9
                    wm_ri = w_k2 * m_ri
                    wm_n = wm_ri / wm_ri.sum(dim=1, keepdim=True).clamp_min(1e-8)
                    exp_next = (wm_n * v_cond.max(dim=2).values).sum(dim=1)
                    u1_o = torch.where(elig_r > 0.5, u1_r, torch.full_like(u1_r, -1e9))
                    u1_o[:, ri] = -1e9
                    rs = (exp_next - u1_o.max(dim=1).values).clamp_min(0.0) * pi_r[:, ri]
                    syn_r[:, ri] = torch.where(m_ri.sum(dim=1) >= 3, rs, torch.zeros_like(rs))
                dv2[b_sub] = dv2[b_sub].scatter(1, top_r_idx, syn_r)

            sobol_surplus = ((t_loo - v1).clamp_min(0.0)) / self.costs.unsqueeze(0)
            raw_u = (v1 / self.costs.unsqueeze(0)) + beta_hor * torch.maximum(dv2, sobol_surplus)
            var_d = (w_norm * ((dk - v1_cond.unsqueeze(1)) ** 2)).sum(dim=1) * ((bessel_bg * prop_bg) ** 2)
            se2 = (var_d / (self.costs.unsqueeze(0) ** 2)) / n_eff_bg.clamp_min(1.5)

            mu0 = self._score_empty(rem_steps).unsqueeze(0)
            diff_u = raw_u - mu0
            ec = elig.sum(dim=1, keepdim=True).clamp_min(1.0)
            dm = (diff_u * elig).sum(dim=1, keepdim=True) / ec
            dv = (((diff_u - dm) ** 2) * elig).sum(dim=1, keepdim=True) / ec
            mse2 = (se2 * elig).sum(dim=1, keepdim=True) / ec
            tau2 = (dv - mse2).clamp_min(0.0)
            sw = (tau2 / (tau2 + 2.0 * se2 + 1e-12)).clamp(0.0, 1.0)
            u_eb = mu0 + sw * diff_u

            sm = torch.where(elig > 0.5, u_eb, torch.full_like(u_eb, -1e9))
            out_s[start:end] = sm

            if self.metric == "accuracy":
                p_curr = self.predict_proba(xq, xq, mf)
                ys = p_curr.argmax(dim=-1, keepdim=True)[:, None, None, :]
                psk = torch.gather(p_1step, dim=-1, index=ys.expand(-1, p_1step.shape[1], self.num_groups, 1)).squeeze(-1)
                af = (p_1step.max(dim=-1).values - psk).clamp_min(0.0)
                ag = (w_norm * af).sum(dim=1) * bessel_bg * prop_bg / self.costs.unsqueeze(0)
                bg = sm.argmax(dim=1, keepdim=True)
                out_b[start:end] = torch.gather(ag, 1, bg).squeeze(1)
            else:
                u1_only = v1 / self.costs.unsqueeze(0)
                bg = sm.argmax(dim=1, keepdim=True)
                out_b[start:end] = torch.gather(u1_only, 1, bg).squeeze(1)

        return out_s, out_b
