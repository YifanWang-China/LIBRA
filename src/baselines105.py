"""Complete SOTA Baseline Suite for Experiment 105 (Public Blind Benchmarks, Seeds 5-9).

Covers all 6 major Active Feature Acquisition paradigms + Same-Predictor LIBRA policy:
  1. FixedMLP        (Static greedy global trajectory + entropy triage; SEFA ICML 2025 repo)
  2. EDDI_CMI        (Ma et al., ICML 2019: Partial-VAE PointNet-Plus generative CMI acquisition)
  3. GDFS            (Covert et al., ICML 2023: Concrete / Gumbel-Softmax dynamic selection)
  4. DIME            (Gadgil et al., ICLR 2024: Discriminative CMI value network)
  5. AACO_kNN        (Valancius et al., ICML 2024: Non-parametric k-NN counterfactual acquisition)
  6. SEFA            (ICML 2025, https://arxiv.org/abs/2508.01957: Stochastic feature-wise encoder + sensitivity)
  7. LIBRA_SamePred  (Pure policy check: LIBRA's Exact Functional Influence + Trapezoidal Bellman Net
                      trained directly on the frozen FixedMLP predictor — zero predictor difference!)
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
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
EXP100 = HERE.parent / "100_scope_public_benchmarks"
if str(EXP100) not in sys.path:
    sys.path.insert(0, str(EXP100))

from baselines100 import (  # noqa: E402
    FixedMLP,
    OfficialBaselinePolicy,
    SamePredictorCounterfactualPolicy,
    _load_sefa_table17_config,
    compute_group_avail,
    fit_official_dime,
    fit_official_fixed_mlp,
    fit_official_gdfs,
    fit_official_sefa,
    groups_to_feat_mask,
)
from datasets100 import BenchmarkSplit  # noqa: E402
from libra105 import (  # noqa: E402
    ExactFunctionalInfluence,
    LIBRAPolicyNet,
    _sample_random_group_masks,
    _sample_singleton_group_masks,
    eval_metric,
)


# ==============================================================================
# 1. EDDI (Ma et al., ICML 2019): Partial-VAE PointNet-Plus Generative CMI
# ==============================================================================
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

        # Per-feature PointNet token encoder: e_j(x_j) = MLP([id_emb_j, val_j])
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

        # Feature decoder p(x | z)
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

        # Label predictor p(y | x_O, mu_z(x_O))
        cls_in = 2 * num_con + num_cat * (most_categories + 2) + latent_dim
        self.cls_in_dim = cls_in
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
        v_tok = torch.cat(val_toks, dim=1)  # [B, D, E]
        id_tok = self.feat_id_emb.unsqueeze(0).expand(bsz, -1, -1)
        tok = self.pnp_mlp(torch.cat([id_tok, v_tok], dim=-1)) * mask.unsqueeze(-1)
        pooled = tok.sum(dim=1)  # Permutation-invariant PointNet sum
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
        """Decode imputed feature matrix x_hat [..., D] from latent z [..., latent_dim]."""
        h = self.dec_net(z)
        parts = []
        if self.num_con > 0:
            mu_x = self.dec_con_mu(h)
            std_x = torch.exp(0.5 * self.dec_con_logvar(h).clamp(-4.0, 2.0))
            parts.append(mu_x + std_x * torch.randn_like(std_x))
        if self.num_cat > 0:
            lg_c = self.dec_cat_logits(h).view(*z.shape[:-1], self.num_cat, self.most_categories + 1)
            # Sample categorical index in {-1 .. most_categories - 1} matching x_std convention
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

        # Batch size scaled inversely with M * G to keep GPU memory tight and fast
        m_mc = self.mc_samples
        chunk = max(16, min(256, 8192 // max(1, m_mc * self.num_groups)))
        out_s = torch.empty((n_tot, self.num_groups), device=self.device)

        is_empty = bool(torch.all(mask_feat == 0).item())
        eff_n = 1 if is_empty else n_tot

        for start in range(0, eff_n, chunk):
            end = min(start + chunk, eff_n)
            xs = x_std[start:end]
            mf = mask_feat[start:end]
            b = len(xs)

            mu_z, lv_z = self.pvae.encode_z(xs, mf)
            # Sample M latent codes z ~ q(z | x_O): [b, M, L]
            eps = torch.randn((b, m_mc, self.pvae.latent_dim), device=self.device)
            z_mc = mu_z.unsqueeze(1) + torch.exp(0.5 * lv_z).unsqueeze(1) * eps
            x_imp = self.pvae.sample_imputations(z_mc)  # [b, M, D]

            # Evaluate candidate groups in chunks if G is large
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


def fit_eddi_cmi(split: BenchmarkSplit, seed: int, device: torch.device, save_dir: Path | None = None) -> EDDICMIPolicy:
    torch.manual_seed(seed + 404)
    np.random.seed(seed + 404)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 404)

    x_tr = split.X_train_std.to(device)
    y_tr = split.y_train.to(device)
    m_tr = split.M_train.to(device)
    mg_av_tr = compute_group_avail(m_tr, split.groups)
    n_tr, n_feat = x_tr.shape
    n_groups = len(split.groups)

    x_va = split.X_val_std.to(device)
    m_va = split.M_val.to(device)
    mg_av_va = compute_group_avail(m_va, split.groups)

    pvae = PartialVAEClassifier(
        num_con=split.num_con,
        num_cat=split.num_cat,
        most_categories=split.most_categories,
        out_dim=split.out_dim,
    ).to(device)

    bsz = 128 if n_tr < 5000 else 256
    epochs = 55
    opt = torch.optim.AdamW(pvae.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    gm_half_va = (torch.rand((len(x_va), n_groups), generator=torch.Generator().manual_seed(seed + 19)) < 0.35).float().to(device) * mg_av_va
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
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_st, save_dir / "eddi_cmi_best.pt")
    pol._step0_cache = None
    return pol


# ==============================================================================
# 2. LIBRA_SamePred: Pure Policy Ablation on Frozen FixedMLP Predictor
# ==============================================================================
class LIBRASamePredPolicy:
    """Runs LIBRA's Exact Functional Influence + Trapezoidal Bellman Net on frozen FixedMLP."""

    def __init__(
        self,
        base_fixed: OfficialBaselinePolicy,
        policy_net: LIBRAPolicyNet,
        split: BenchmarkSplit,
    ):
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
            xs = x_std[s:e]
            mf = mask_feat[s:e]
            mg_acq = mask_group_acq[s:e]
            mg_av = mask_group_avail[s:e]

            inp = self.model.input_layer(xs, mf)
            probs = F.softmax(self.model.predictor(inp), dim=-1)
            # Dummy zero pred_h of dim 0 -> raw_enc IS inp!
            u1, qk = self.policy_net(inp, inp[:, :0], probs, mg_acq, rem_steps=k_eff)
            elig = (1.0 - mg_acq) * mg_av
            ch = u1 if k_eff == 1 else qk
            sm = torch.where(elig > 0.5, ch, torch.full_like(ch, -1e9))
            out_s[s:e] = sm
            best_g = sm.argmax(dim=1, keepdim=True)
            u1_el = torch.where(elig > 0.5, u1, torch.full_like(u1, -1e9))
            out_b[s:e] = torch.gather(u1_el, 1, best_g).squeeze(1)
        return out_s, out_b


def fit_libra_same_pred(base_fixed: OfficialBaselinePolicy, split: BenchmarkSplit, seed: int) -> LIBRASamePredPolicy:
    """Train LIBRA Stage-2 PolicyNet directly on frozen FixedMLP (zero predictor change!)."""
    from sklearn.metrics import auc as sk_auc

    device = base_fixed.model.device
    fmodel: FixedMLP = base_fixed.model.eval()
    torch.manual_seed(seed + 707)
    np.random.seed(seed + 707)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 707)

    x_tr = split.X_train_std.to(device)
    y_tr = split.y_train.to(device)
    m_tr = split.M_train.to(device)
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
        pc_nxt = fmodel.predict(
            xs_c.unsqueeze(1).expand(n_cal, n_groups, n_feat).reshape(n_cal * n_groups, n_feat),
            mfn_c,
        ).view(n_cal, n_groups, split.out_dim)
        el_c = (1.0 - mg_c) * gav_c
        r1_c = inf_gen.compute(pc_nxt, pc_old.unsqueeze(1).expand_as(pc_nxt), mode="one_step") / costs_t.unsqueeze(0)
        rt_c = inf_gen.compute(pc_nxt, pc_old.unsqueeze(1).expand_as(pc_nxt), mode="trajectory") / costs_t.unsqueeze(0)
        el_cnt = el_c.sum().clamp_min(1.0)
        rms_u1 = float(torch.sqrt(((r1_c ** 2) * el_c).sum() / el_cnt).clamp_min(1e-5).item())
        rms_qk = float(torch.sqrt(((rt_c ** 2) * el_c).sum() / el_cnt).clamp_min(1e-5).item())

    policy_net = LIBRAPolicyNet(
        raw_in_dim=fmodel.in_dim,
        pred_hidden_dim=0,
        out_dim=split.out_dim,
        num_groups=n_groups,
        max_budget=split.max_budget,
        hidden_dim=256,
    ).to(device)
    policy_net.scale_u1.fill_(rms_u1)
    policy_net.scale_qk.fill_(rms_qk)

    target_net = LIBRAPolicyNet(
        raw_in_dim=fmodel.in_dim,
        pred_hidden_dim=0,
        out_dim=split.out_dim,
        num_groups=n_groups,
        max_budget=split.max_budget,
        hidden_dim=256,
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
                    u1_n, qk_n = policy_net(inp1, inp1[:, :0], p1_f, mg1_f, rem_steps=kr - 1)
                    qn = (0.5 * u1_n if kr == 2 else qk_n).view(b0, n_groups, n_groups)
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
    x_va = split.X_val_std.to(device)
    m_va = split.M_val.to(device)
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
                xs_rep = xs.unsqueeze(1).expand(b, n_groups, n_feat).reshape(b * n_groups, n_feat)
                inp_next = fmodel.input_layer(xs_rep, mf_next)
                p_next = F.softmax(fmodel.predictor(inp_next), dim=-1).view(b, n_groups, split.out_dim)

                k_next = (k_rem - 1).clamp_min(1).unsqueeze(1).expand(b, n_groups).reshape(b * n_groups)
                u1_tn, qk_tn = target_net(inp_next, inp_next[:, :0], p_next.reshape(b * n_groups, split.out_dim), mg_next.reshape(b * n_groups, n_groups), rem_steps=k_next)
                q_nr = torch.where((k_rem == 2).view(b, 1, 1), 0.5 * u1_tn.view(b, n_groups, n_groups), qk_tn.view(b, n_groups, n_groups))
                el_n = (1.0 - mg_next) * gav.unsqueeze(1)
                he_n = el_n.max(dim=-1).values > 0.5
                mx_qn = torch.where(he_n, torch.where(el_n > 0.5, q_nr, torch.full_like(q_nr, -1e9)).max(dim=-1).values, torch.zeros((b, n_groups), device=device))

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
                    pk_v = sf_v.argmax(dim=1)
                    mg_v.scatter_(1, pk_v.unsqueeze(1), 1.0)
                    mf_v = groups_to_feat_mask(mg_v, split.groups, n_feat) * m_va
                    cv.append(eval_metric(pol.predict_proba(x_va, x_va, mf_v), split.y_val, split.metric))
                va_auc = float(sk_auc(np.arange(split.max_budget + 1), np.asarray(cv)) / split.max_budget)
                if va_auc > best_sc + 1e-5:
                    best_sc = va_auc
                    best_st = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}

    policy_net.load_state_dict(best_st)
    policy_net.eval()
    return pol
