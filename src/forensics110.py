"""Core Models & Data Wrappers for Experiment 110 (Policy Forensics, On-Policy Bellman Rollout & Transfer Standardization Ablation).

Strict Zero-Leakage & Single-Predictor Decoupling:
  - Part A & Part B reuse `DualScaleCrossResPredictor` (`samepred_models107`), evaluating:
      1. `DIME_Policy_SameStrong`
      2. `LIBRA_NoDeconf_SameStrong` (`deconfound=False`)
      3. `LIBRA_Deconf_SameStrong` (`deconfound=True`)
      4. `LIBRA_OnPolicy_Deconf_SameStrong` (multi-step epsilon-greedy on-policy rollout + pbar deconfounding + Double-Q)
    on the EXACT same frozen Stage-1 predictor (`max_b0_parity_err < 1e-12`).
  - Part B additionally runs an exact paired unit-shift ablation on cross-system zero-shot transfer:
    `NoTargetStd` (Source train standardization applied raw to Target Test) vs `UnlabeledTargetStd`
    (Target unlabeled dev partition standardization).
  - Part C adapts `DIME_Policy_SameStrong` and `LIBRA_OnPolicy_Deconf_SameStrong` cleanly onto
    `CausalMNARBenchmark` using the exact same frozen Stage-1 `obs_pred`, evaluating World A vs World B (`do(acquire)`).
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
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, auc as sk_auc, roc_auc_score

# Enforce single-threaded Arrow/BLAS worker safety before reading clinical parquets
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP100 = ROOT / "experiments" / "100_scope_public_benchmarks"
EXP106 = ROOT / "experiments" / "106_libra_tricohort_nmi"
EXP107 = ROOT / "experiments" / "107_libra_clinical_decoupling_and_transfer"
EXP108 = ROOT / "experiments" / "108_libra_mnar_causal_intervention"

for _p in (str(EXP100), str(EXP106), str(EXP107), str(EXP108)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset106 import (  # noqa: E402
    ClinicalCohortSplit,
    EICU_PANEL_ANALYTES,
    FOUR_PANELS,
    MIMIC_PANEL_ANALYTES,
    NPJ_V2_DIR,
    REL_COST_MAP,
    TUBE_ML_MAP,
    load_clinical_task,
)
from datasets100 import _fit_transforms  # noqa: E402
from models106 import (  # noqa: E402
    ClinicalLIBRAModel,
    DualScaleCrossResPredictor,
    ExactFunctionalInfluence,
    LIBRAPolicyNet,
    panel_mask_to_feat_mask,
    sample_clinical_panel_masks,
)
from mnar_sim108 import (  # noqa: E402
    CausalMNARBenchmark,
    SimLIBRAAgent,
    _acq_to_feat_mask,
    _avail_groups,
    _sample_masks,
)
from samepred_models107 import DIMEValueNetSamePred, _extract_src_tensors  # noqa: E402
from transfer_data107 import CrossSystemTransferSplit, SHARED_PANEL_ANALYTES  # noqa: E402

log_eps = 1e-7


# ==============================================================================
# Part A / B: On-Policy Multi-Step Bellman + Double-Q + p_bar Deconfounding (Clinical)
# ==============================================================================
def fit_libra_on_policy_clinical(
    predictor: DualScaleCrossResPredictor,
    split,
    seed: int,
    device: torch.device,
) -> ClinicalLIBRAModel:
    """Train LIBRA PolicyNet on frozen Stage-1 predictor with true multi-step on-policy rollouts + Double-Q + pbar deconfounding."""
    torch.manual_seed(seed + 777)
    np.random.seed(seed + 777)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 777)

    xs_tr, xc_tr, y_tr, m_tr, pav_tr, xs_va, xc_va, y_va, m_va, pav_va = _extract_src_tensors(split, device)
    n_tr, n_feat = xs_tr.shape
    n_pan = len(split.panel_groups)
    y_va_np = y_va.cpu().numpy()

    with torch.no_grad():
        obs_tok_tr = torch.cat(
            [predictor.precompute_obs_tokens(xs_tr[i:i + 2048], xc_tr[i:i + 2048]) for i in range(0, n_tr, 2048)],
            dim=0,
        )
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
        mfn_c = pm_to_mf_fast(
            pmn_c.reshape(n_cal * n_pan, n_pan),
            md_c.unsqueeze(1).expand(n_cal, n_pan, n_feat).reshape(n_cal * n_pan, n_feat),
        )
        lg_n, _ = predictor.forward_from_obs_tokens(
            ot_c.unsqueeze(1).expand(n_cal, n_pan, n_feat, predictor.tok_dim).reshape(n_cal * n_pan, n_feat, predictor.tok_dim),
            mfn_c,
            calibrated=True,
        )
        pc_n = F.softmax(lg_n, dim=-1).view(n_cal, n_pan, 2)
        el_c = (1.0 - pm_c) * pav_c
        r1_c = inf_gen.compute(pc_n, pc_o.unsqueeze(1).expand_as(pc_n), mode="one_step") / costs_t.unsqueeze(0)
        rt_c = inf_gen.compute(pc_n, pc_o.unsqueeze(1).expand_as(pc_n), mode="trajectory") / costs_t.unsqueeze(0)
        cnt_c = el_c.sum().clamp_min(1.0)
        rms_u1 = float(torch.sqrt(((r1_c ** 2) * el_c).sum() / cnt_c).clamp_min(1e-5).item())
        rms_qk = float(torch.sqrt(((rt_c ** 2) * el_c).sum() / cnt_c).clamp_min(1e-5).item())

    policy_net = LIBRAPolicyNet(
        raw_in_dim=predictor.raw_summary_dim,
        pred_hidden_dim=predictor.hidden_dim,
        out_dim=2,
        num_groups=n_pan,
        max_budget=n_pan,
        hidden_dim=256,
    ).to(device)
    policy_net.scale_u1.fill_(rms_u1)
    policy_net.scale_qk.fill_(rms_qk)

    target_net = LIBRAPolicyNet(
        raw_in_dim=predictor.raw_summary_dim,
        pred_hidden_dim=predictor.hidden_dim,
        out_dim=2,
        num_groups=n_pan,
        max_budget=n_pan,
        hidden_dim=256,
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
    eps_sched = np.linspace(0.35, 0.05, epochs_q)

    for ep in range(1, epochs_q + 1):
        eps_ep = float(eps_sched[ep - 1])
        for _ in range(steps_per_ep):
            idx = torch.randint(0, n_tr, (bsz_pol,), device=device)
            xs, xc, ot, md, pav = xs_tr[idx], xc_tr[idx], obs_tok_tr[idx], m_tr[idx], pav_tr[idx]
            b = len(idx)

            # Generate true multi-step on-policy trajectory states alongside zero-start and exploratory states
            policy_net.eval()
            with torch.no_grad():
                n_on = b // 2  # rolled out 2 sequential steps -> zero state (n_on) + step-1 state (n_on)
                n_rnd = b - n_on
                xs_on, xc_on, ot_on, md_on, pav_on = xs[:n_on], xc[:n_on], ot[:n_on], md[:n_on], pav[:n_on]

                pm_0 = torch.zeros((n_on, n_pan), device=device)
                mf_0 = pm_to_mf_fast(pm_0, md_on)
                raw_0 = predictor.encode_raw(xs_on, xc_on, mf_0)
                lg_0, hf_0 = predictor.forward_from_obs_tokens(ot_on, mf_0, calibrated=True)
                p_0 = F.softmax(lg_0, dim=-1)
                k_0 = torch.randint(1, min(3, n_pan) + 1, (n_on,), device=device)
                _, qk_0 = policy_net(raw_0, hf_0, p_0, pm_0, rem_steps=k_0)
                sc_0 = torch.where(pav_on > 0.5, qk_0, torch.full_like(qk_0, -1e9))
                act_greedy = F.one_hot(sc_0.argmax(dim=-1), n_pan).float()
                rnd_scores = torch.rand_like(sc_0) * pav_on - 1e6 * (1.0 - pav_on)
                act_rand = F.one_hot(rnd_scores.argmax(dim=-1), n_pan).float()
                use_g = torch.bernoulli(torch.full((n_on, 1), 1.0 - eps_ep, device=device))
                has_av = pav_on.max(dim=-1, keepdim=True).values > 0.5
                pm_1 = ((use_g * act_greedy + (1.0 - use_g) * act_rand) * has_av.float()) * pav_on

                # Also advance step-1 -> step-2 for half of n_on to cover depth 2
                n_on2 = n_on // 2
                pm_2_src = pm_1[:n_on2]
                mf_1sub = pm_to_mf_fast(pm_2_src, md_on[:n_on2])
                raw_1s = predictor.encode_raw(xs_on[:n_on2], xc_on[:n_on2], mf_1sub)
                lg_1s, hf_1s = predictor.forward_from_obs_tokens(ot_on[:n_on2], mf_1sub, calibrated=True)
                p_1s = F.softmax(lg_1s, dim=-1)
                el_1s = (1.0 - pm_2_src) * pav_on[:n_on2]
                _, qk_1s = policy_net(raw_1s, hf_1s, p_1s, pm_2_src, rem_steps=1)
                sc_1s = torch.where(el_1s > 0.5, qk_1s, torch.full_like(qk_1s, -1e9))
                act2_g = F.one_hot(sc_1s.argmax(dim=-1), n_pan).float()
                act2_r = F.one_hot((torch.rand_like(sc_1s) * el_1s - 1e6 * (1.0 - el_1s)).argmax(dim=-1), n_pan).float()
                use_g2 = torch.bernoulli(torch.full((n_on2, 1), 1.0 - eps_ep, device=device))
                has_av2 = el_1s.max(dim=-1, keepdim=True).values > 0.5
                pm_2 = torch.maximum(pm_2_src, (use_g2 * act2_g + (1.0 - use_g2) * act2_r) * has_av2.float()) * pav_on[:n_on2]

                # Combine {zero, on-policy step-1, on-policy step-2, random exploration} states
                xs_b = torch.cat([xs_on, xs_on[n_on2:], xs_on[:n_on2], xs[n_on:]], dim=0)
                xc_b = torch.cat([xc_on, xc_on[n_on2:], xc_on[:n_on2], xc[n_on:]], dim=0)
                ot_b = torch.cat([ot_on, ot_on[n_on2:], ot_on[:n_on2], ot[n_on:]], dim=0)
                md_b = torch.cat([md_on, md_on[n_on2:], md_on[:n_on2], md[n_on:]], dim=0)
                pav_b = torch.cat([pav_on, pav_on[n_on2:], pav_on[:n_on2], pav[n_on:]], dim=0)
                pm_acq = torch.cat([pm_0, pm_1[n_on2:], pm_2, sample_clinical_panel_masks(pav[n_on:], device)], dim=0)
                b_tot = len(xs_b)

                k_rem = torch.randint(1, min(3, n_pan) + 1, (b_tot,), device=device)
                k_rem[:n_on // 2] = 1
                k_rem[n_on // 2:n_on] = min(2, n_pan)
                k_rem[n_on:n_on + (n_on - n_on2)] = 1

                mf_cur = pm_to_mf_fast(pm_acq, md_b)
                raw_cur = predictor.encode_raw(xs_b, xc_b, mf_cur)
                lg_cur, hf_cur = predictor.forward_from_obs_tokens(ot_b, mf_cur, calibrated=True)
                p_cur = F.softmax(lg_cur, dim=-1)

                pm_next = torch.maximum(pm_acq.unsqueeze(1), eye_p.unsqueeze(0)) * pav_b.unsqueeze(1)
                mf_next = pm_to_mf_fast(
                    pm_next.reshape(b_tot * n_pan, n_pan),
                    md_b.unsqueeze(1).expand(b_tot, n_pan, n_feat).reshape(b_tot * n_pan, n_feat),
                )
                ot_rep = ot_b.unsqueeze(1).expand(b_tot, n_pan, n_feat, predictor.tok_dim).reshape(b_tot * n_pan, n_feat, predictor.tok_dim)
                lg_next, hf_next = predictor.forward_from_obs_tokens(ot_rep, mf_next, calibrated=True)
                p_next = F.softmax(lg_next, dim=-1).view(b_tot, n_pan, 2)

                xs_rep = xs_b.unsqueeze(1).expand(b_tot, n_pan, n_feat).reshape(b_tot * n_pan, n_feat)
                xc_rep = xc_b.unsqueeze(1).expand(b_tot, n_pan, n_feat).reshape(b_tot * n_pan, n_feat)
                raw_next = predictor.encode_raw(xs_rep, xc_rep, mf_next)
                k_next = (k_rem - 1).clamp_min(1).unsqueeze(1).expand(b_tot, n_pan).reshape(b_tot * n_pan)

                # Double-Q: action selected by online policy_net, evaluated by target_net
                _, qk_on = policy_net(raw_next, hf_next, p_next.reshape(b_tot * n_pan, 2), pm_next.reshape(b_tot * n_pan, n_pan), rem_steps=k_next)
                _, qk_tn = target_net(raw_next, hf_next, p_next.reshape(b_tot * n_pan, 2), pm_next.reshape(b_tot * n_pan, n_pan), rem_steps=k_next)
                el_n = (1.0 - pm_next) * pav_b.unsqueeze(1)
                he_n = el_n.max(dim=-1).values > 0.5
                a_star = torch.where(el_n > 0.5, qk_on.view(b_tot, n_pan, n_pan), torch.full((b_tot, n_pan, n_pan), -1e9, device=device)).argmax(dim=-1, keepdim=True)
                mx_qn = torch.where(he_n, qk_tn.view(b_tot, n_pan, n_pan).gather(-1, a_star).squeeze(-1), torch.zeros((b_tot, n_pan), device=device))

            policy_net.train()
            elig_cur = (1.0 - pm_acq) * pav_b
            denom = elig_cur.sum().clamp_min(1.0)
            pred_u1, pred_qk, log_pbar = policy_net.forward_with_pbar(raw_cur, hf_cur, p_cur, pm_acq, rem_steps=k_rem)
            l_pbar = (-(p_next.detach() * log_pbar).sum(dim=-1) * elig_cur).sum() / denom

            with torch.no_grad():
                if ep >= 2:
                    _, _, log_pb_ref = target_net.forward_with_pbar(raw_cur, hf_cur, p_cur, pm_acq, rem_steps=k_rem)
                    p_base = log_pb_ref.exp()
                else:
                    p_base = p_cur.unsqueeze(1).expand_as(p_next)
                r_1step = inf_gen.compute(p_next, p_base, mode="one_step") / costs_t.unsqueeze(0)
                r_traj = inf_gen.compute(p_next, p_base, mode="trajectory") / costs_t.unsqueeze(0)
                kf = k_rem.float().unsqueeze(1)
                y_qk = torch.where((k_rem == 1).view(b_tot, 1), 0.5 * r_traj, ((kf - 0.5) / kf) * r_traj + ((kf - 1.0) / kf) * mx_qn)

            loss_q = (
                ((((pred_u1 - r_1step) / rms_u1) ** 2) * elig_cur).sum() / denom
                + ((((pred_qk - y_qk) / rms_qk) ** 2) * elig_cur).sum() / denom
                + 0.5 * l_pbar
            )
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
# Crash-Proof PyArrow-Categorical ICU Loader & Part B Transfer Standardization
# ==============================================================================
_RAW_ICU_CACHE: dict[tuple[str, bool], dict] = {}


def safe_extract_external_icu_raw(cohort_key: str, harmonized: bool = False) -> dict:
    """Bit-identical replacement for dataset106._load_external_icu_cohort / transfer_data107._extract_harmonized_raw.

    Uses PyArrow dictionary/categorical decoding (`to_pandas(categories=...)`) on million-row
    `events.parquet` & `reports.parquet` to eliminate Windows/Python 3.13/NumPy 2.3 `dtype('O')`
    access violations (`0xc0000005`) while caching raw extracted tensors in RAM across seeds.
    """
    cache_k = (cohort_key, harmonized)
    if cache_k in _RAW_ICU_CACHE:
        return _RAW_ICU_CACHE[cache_k]

    folder = NPJ_V2_DIR / cohort_key
    windows = pq.read_table(folder / "windows.parquet", use_threads=False).to_pandas(
        categories=["patient_id", "window", "partition"]
    ).reset_index(drop=True)
    events = pq.read_table(folder / "events.parquet", use_threads=False).to_pandas(
        categories=["patient_id", "window", "report_id", "panel", "key"]
    )
    reports = pq.read_table(folder / "reports.parquet", use_threads=False).to_pandas(
        categories=["patient_id", "window", "report_id", "panel"]
    )

    panels = FOUR_PANELS
    if harmonized:
        panel_analytes = SHARED_PANEL_ANALYTES
    else:
        panel_analytes = MIMIC_PANEL_ANALYTES if cohort_key == "mimic" else EICU_PANEL_ANALYTES
    periods = ["pre_op", "w0_6", "w6_24", "w24_72"]
    win_names = ["w0_6", "w6_24", "w24_72"]
    win_starts = {"w0_6": 0.0, "w6_24": 6.0, "w24_72": 24.0}
    per_map = {w: i for i, w in enumerate(periods)}
    wname_map = {w: i for i, w in enumerate(win_names)}

    win_pid_str = windows["patient_id"].astype(str)
    pids = pd.Index(win_pid_str.drop_duplicates())
    all_keys = sorted(set(k for ks in panel_analytes.values() for k in ks))
    n_pat, n_per, n_key = len(pids), len(periods), len(all_keys)
    key_map = {k: i for i, k in enumerate(all_keys)}

    ev = events[events["panel"].isin(panels) & events["window"].isin(periods) & events["key"].isin(all_keys)].copy()
    ev = ev.sort_values("rel_h", kind="stable")
    ev["seq_ord"] = np.arange(len(ev), dtype=np.int32)

    hist_grp = ev.groupby(["patient_id", "window", "key"], observed=True).agg(
        last=("value", "last"),
        minimum=("value", "min"),
        maximum=("value", "max"),
        hours=("rel_h", "last"),
        order=("seq_ord", "last"),
    ).reset_index()

    cat_pid_map = pids.get_indexer(hist_grp["patient_id"].cat.categories.astype(str))
    p_ix = cat_pid_map[hist_grp["patient_id"].cat.codes.to_numpy()]
    cat_w_map = hist_grp["window"].cat.categories.astype(str).map(per_map).fillna(-1).to_numpy(dtype=np.int64)
    w_ix = cat_w_map[hist_grp["window"].cat.codes.to_numpy()]
    cat_k_map = hist_grp["key"].cat.categories.astype(str).map(key_map).fillna(-1).to_numpy(dtype=np.int64)
    k_ix = cat_k_map[hist_grp["key"].cat.codes.to_numpy()]

    t_last = np.full((n_pat, n_per, n_key), np.nan, dtype=np.float32)
    t_min = np.full((n_pat, n_per, n_key), np.inf, dtype=np.float32)
    t_max = np.full((n_pat, n_per, n_key), -np.inf, dtype=np.float32)
    t_hrs = np.full((n_pat, n_per, n_key), np.nan, dtype=np.float32)
    t_ord = np.full((n_pat, n_per, n_key), -1, dtype=np.int32)

    t_last[p_ix, w_ix, k_ix] = hist_grp["last"].to_numpy(np.float32)
    t_min[p_ix, w_ix, k_ix] = hist_grp["minimum"].to_numpy(np.float32)
    t_max[p_ix, w_ix, k_ix] = hist_grp["maximum"].to_numpy(np.float32)
    t_hrs[p_ix, w_ix, k_ix] = hist_grp["hours"].to_numpy(np.float32)
    t_ord[p_ix, w_ix, k_ix] = hist_grp["order"].to_numpy(np.int32)

    rep_sub = reports[reports["panel"].isin(panels) & reports["window"].isin(periods)].drop_duplicates(
        ["patient_id", "window", "panel", "report_id"]
    )
    rep_cnt_grp = rep_sub.groupby(["patient_id", "window"], observed=True).size().reset_index(name="cnt")
    t_repcnt = np.zeros((n_pat, n_per), dtype=np.float32)
    rc_pid_map = pids.get_indexer(rep_cnt_grp["patient_id"].cat.categories.astype(str))
    rc_p_ix = rc_pid_map[rep_cnt_grp["patient_id"].cat.codes.to_numpy()]
    rc_w_map = rep_cnt_grp["window"].cat.categories.astype(str).map(per_map).fillna(-1).to_numpy(dtype=np.int64)
    rc_w_ix = rc_w_map[rep_cnt_grp["window"].cat.codes.to_numpy()]
    t_repcnt[rc_p_ix, rc_w_ix] = rep_cnt_grp["cnt"].to_numpy(np.float32)

    n_rows = len(windows)
    row_pat = pids.get_indexer(win_pid_str)
    row_stg = windows["window"].astype(str).map(wname_map).to_numpy(int)

    if harmonized:
        stat_cols = ["age", "female", "window_start_h"]
    elif cohort_key == "mimic":
        stat_cols = ["age", "female", "csurg_flag", "cvicu_flag", "adm_emergency", "adm_elective", "window_start_h"]
    else:
        stat_cols = ["age", "female", "cabg_flag", "valve_flag", "csicu_flag", "teaching", "window_start_h"]

    x_stat = windows[stat_cols].to_numpy(dtype=np.float32)
    m_stat = (~np.isnan(x_stat)).astype(np.float32)
    x_stat = np.where(m_stat > 0.5, x_stat, 0.0)

    stg_oh = np.zeros((n_rows, 3), dtype=np.float32)
    stg_oh[np.arange(n_rows), row_stg] = 1.0
    m_stg = np.ones((n_rows, 3), dtype=np.float32)

    prior_rc = np.zeros((n_rows, 1), dtype=np.float32)
    last_mat = np.zeros((n_rows, n_key), dtype=np.float32)
    min_mat = np.zeros((n_rows, n_key), dtype=np.float32)
    max_mat = np.zeros((n_rows, n_key), dtype=np.float32)
    age_mat = np.zeros((n_rows, n_key), dtype=np.float32)
    obs_mat = np.zeros((n_rows, n_key), dtype=np.float32)

    for stg in range(3):
        rm = row_stg == stg
        ri = np.flatnonzero(rm)
        pi = row_pat[ri]
        ord_s = t_ord[pi, :stg + 1, :]
        best_p = ord_s.argmax(axis=1)
        has_obs = ord_s.max(axis=1) >= 0
        obs_f = has_obs.astype(np.float32)

        lv = np.take_along_axis(t_last[pi, :stg + 1, :], best_p[:, None, :], axis=1)[:, 0]
        lh = np.take_along_axis(t_hrs[pi, :stg + 1, :], best_p[:, None, :], axis=1)[:, 0]
        mnv = t_min[pi, :stg + 1, :].min(axis=1)
        mxv = t_max[pi, :stg + 1, :].max(axis=1)
        agv = np.clip(win_starts[win_names[stg]] - lh, 0.0, 720.0)

        obs_mat[ri] = obs_f
        last_mat[ri] = np.where(has_obs & np.isfinite(lv), lv, 0.0)
        min_mat[ri] = np.where(has_obs & np.isfinite(mnv), mnv, 0.0)
        max_mat[ri] = np.where(has_obs & np.isfinite(mxv), mxv, 0.0)
        age_mat[ri] = np.where(has_obs & np.isfinite(agv), agv, 0.0)
        prior_rc[ri, 0] = t_repcnt[pi, :stg + 1].sum(axis=1)

    x_free = np.concatenate([x_stat, stg_oh, prior_rc, last_mat, min_mat, max_mat, age_mat], axis=1).astype(np.float32)
    m_free = np.concatenate([m_stat, m_stg, np.ones((n_rows, 1), dtype=np.float32), obs_mat, obs_mat, obs_mat, obs_mat], axis=1).astype(np.float32)
    num_free = x_free.shape[1]

    post_ev = ev[ev["window"].isin(win_names)].copy()
    first_grp = post_ev.groupby(["patient_id", "window", "panel", "key"], observed=True)["value"].first().unstack(["panel", "key"])
    first_grp.index = pd.MultiIndex.from_arrays([
        first_grp.index.get_level_values(0).astype(str),
        first_grp.index.get_level_values(1).astype(str),
    ])
    first_grp.columns = pd.MultiIndex.from_arrays([
        first_grp.columns.get_level_values(0).astype(str),
        first_grp.columns.get_level_values(1).astype(str),
    ])
    win_mindex = pd.MultiIndex.from_arrays([win_pid_str, windows["window"].astype(str)])
    first_aligned = first_grp.reindex(win_mindex)

    panel_groups: list[tuple[int, ...]] = []
    x_pan_list, m_pan_list, p_avail_list = [], [], []
    cur_idx = num_free

    for p_name in panels:
        g_indices = []
        has_any = np.zeros(n_rows, dtype=np.float32)
        for a_key in panel_analytes[p_name]:
            if (p_name, a_key) in first_aligned.columns:
                vals = first_aligned[(p_name, a_key)].to_numpy(dtype=np.float32)
                obs = np.isfinite(vals).astype(np.float32)
                vals_clean = np.where(obs > 0.5, vals, 0.0)
            else:
                vals_clean = np.zeros(n_rows, dtype=np.float32)
                obs = np.zeros(n_rows, dtype=np.float32)
            has_any = np.maximum(has_any, obs)
            x_pan_list.append(vals_clean)
            m_pan_list.append(obs)
            g_indices.append(cur_idx)
            cur_idx += 1
        panel_groups.append(tuple(g_indices))
        p_avail_list.append(has_any)

    X_all = torch.from_numpy(np.column_stack([x_free] + x_pan_list).astype(np.float32))
    M_all = torch.from_numpy(np.column_stack([m_free] + m_pan_list).astype(np.float32))
    P_all = torch.from_numpy(np.column_stack(p_avail_list).astype(np.float32))
    Y_all = torch.from_numpy(windows["event"].to_numpy(dtype=np.int64))

    tr_m = (windows["partition"] == "development").to_numpy()
    va_m = (windows["partition"] == "calibration").to_numpy()
    te_m = (windows["partition"] == "test").to_numpy()

    te_win = windows.loc[te_m]
    _, anon_pat_cluster = np.unique(te_win["patient_id"].astype(str).to_numpy(), return_inverse=True)
    if "hospitalid" in te_win.columns:
        _, anon_hosp_cluster = np.unique(te_win["hospitalid"].astype(str).to_numpy(), return_inverse=True)
        n_test_hosps = int(te_win["hospitalid"].nunique())
    else:
        anon_hosp_cluster = None
        n_test_hosps = 1

    subgroups: dict[str, np.ndarray] = {
        "All_Holdout": np.ones(len(te_win), dtype=bool),
        "Age_ge_70": (te_win["age"] >= 70.0).to_numpy(),
        "Age_lt_70": (te_win["age"] < 70.0).to_numpy(),
        "Female": (te_win["female"] > 0.5).to_numpy(),
        "Male": (te_win["female"] <= 0.5).to_numpy(),
    }
    if not harmonized:
        subgroups["Window_0_6h"] = (te_win["window"].astype(str) == "w0_6").to_numpy()
        subgroups["Window_6_24h"] = (te_win["window"].astype(str) == "w6_24").to_numpy()
        subgroups["Window_24_72h"] = (te_win["window"].astype(str) == "w24_72").to_numpy()
    if cohort_key == "eicu":
        subgroups["Teaching_Hospital"] = (te_win["teaching"] > 0.5).to_numpy()
        subgroups["NonTeaching_Hospital"] = (te_win["teaching"] <= 0.5).to_numpy()

    summary = {
        "train_windows": int(tr_m.sum()),
        "val_windows": int(va_m.sum()),
        "test_windows": int(te_m.sum()),
        "train_admissions": int(win_pid_str[tr_m].nunique()),
        "val_admissions": int(win_pid_str[va_m].nunique()),
        "test_admissions": int(te_win["patient_id"].astype(str).nunique()),
        "test_hospitals": n_test_hosps,
        "train_event_rate": float(Y_all[tr_m].float().mean().item()),
        "val_event_rate": float(Y_all[va_m].float().mean().item()),
        "test_event_rate": float(Y_all[te_m].float().mean().item()),
        "num_free_features": int(num_free),
        "num_panel_features": int(X_all.shape[1] - num_free),
        "num_total_features": int(X_all.shape[1]),
    }

    del windows, events, reports, ev, post_ev, first_grp, first_aligned, te_win
    out = {
        "X_all": X_all,
        "M_all": M_all,
        "P_all": P_all,
        "Y_all": Y_all,
        "tr_m": tr_m,
        "va_m": va_m,
        "te_m": te_m,
        "num_free": num_free,
        "panel_groups": tuple(panel_groups),
        "pat_clusters": anon_pat_cluster,
        "hosp_clusters": anon_hosp_cluster,
        "subgroups": subgroups,
        "n_test_hosps": n_test_hosps,
        "summary": summary,
    }
    _RAW_ICU_CACHE[cache_k] = out
    return out


def safe_load_clinical_task(task_name: str, dev_seed: int = 0, allow_test: bool = False) -> ClinicalCohortSplit:
    """Drop-in crash-proof loader delegating Fuwai to dataset106 and MIMIC/eICU to PyArrow-Categorical."""
    key = task_name.lower().strip()
    if key in ("fuwai_decompensation", "critical_decompensation", "fuwai_aki_6_72h", "future_aki_6_72h"):
        return load_clinical_task(task_name, dev_seed=dev_seed, allow_test=allow_test)
    if key not in ("mimic_cvicu", "eicu_multicenter"):
        raise ValueError(f"Unknown clinical task {task_name!r}")

    ckey = "mimic" if key == "mimic_cvicu" else "eicu"
    raw = safe_extract_external_icu_raw(ckey, harmonized=False)
    tr_m, va_m, te_m = raw["tr_m"], raw["va_m"], raw["te_m"]
    X_all, M_all, P_all, Y_all = raw["X_all"], raw["M_all"], raw["P_all"], raw["Y_all"]
    s_tr, s_va, s_te, c_tr, c_va, c_te = _fit_transforms(
        X_all[tr_m], X_all[va_m], X_all[te_m],
        M_all[tr_m], M_all[va_m], M_all[te_m],
        num_con=X_all.shape[1], num_cat=0, seed=202610 + dev_seed,
        size_normal=1e-5, ratio_uniform=0.05,
    )
    costs = np.array([REL_COST_MAP[p] for p in FOUR_PANELS], dtype=np.float32)
    tubes = np.array([TUBE_ML_MAP[p] for p in FOUR_PANELS], dtype=np.float32)
    label = "MIMIC-IV CVICU (Boston, USA)" if ckey == "mimic" else "eICU v2.0 (14 External US Hospitals)"
    return ClinicalCohortSplit(
        task_name=key,
        cohort_label=label,
        num_free=raw["num_free"],
        num_total_features=int(X_all.shape[1]),
        panel_names=FOUR_PANELS,
        panel_groups=raw["panel_groups"],
        panel_costs=costs,
        panel_tube_ml=tubes,
        X_train_std=s_tr, X_val_std=s_va, X_test_std=s_te if allow_test else None,
        X_train_cdf=c_tr, X_val_cdf=c_va, X_test_cdf=c_te if allow_test else None,
        M_train=M_all[tr_m], M_val=M_all[va_m], M_test=M_all[te_m] if allow_test else None,
        P_avail_train=P_all[tr_m], P_avail_val=P_all[va_m], P_avail_test=P_all[te_m] if allow_test else None,
        y_train=Y_all[tr_m], y_val=Y_all[va_m], y_test=Y_all[te_m] if allow_test else None,
        test_cluster_idx=raw["pat_clusters"] if allow_test else None,
        test_hosp_cluster_idx=raw["hosp_clusters"] if allow_test else None,
        test_subgroups=raw["subgroups"] if allow_test else None,
        cohort_summary=raw["summary"],
    )


def load_harmonized_transfer_with_std_ablation(
    direction: str,
    dev_seed: int = 0,
    allow_test: bool = True,
) -> tuple[CrossSystemTransferSplit, torch.Tensor | None, torch.Tensor | None]:
    """Return UnlabeledTargetStd CrossSystemTransferSplit plus NoTargetStd (Source-only std) target tensors."""
    key = direction.lower().strip()
    if key == "mimic_to_eicu":
        src_key, tgt_key = "mimic", "eicu"
        src_lbl = "MIMIC-IV CVICU (Boston, USA)"
        tgt_lbl = "eICU v2.0 (14 External US Hospitals)"
    elif key == "eicu_to_mimic":
        src_key, tgt_key = "eicu", "mimic"
        src_lbl = "eICU v2.0 (61 Source US Hospitals)"
        tgt_lbl = "MIMIC-IV CVICU (Boston, USA)"
    else:
        raise ValueError(f"Unknown direction {direction!r}")

    src = safe_extract_external_icu_raw(src_key, harmonized=True)
    tgt = safe_extract_external_icu_raw(tgt_key, harmonized=True)

    s_tr, s_va, s_tgt_raw, c_tr, c_va, c_tgt_raw = _fit_transforms(
        src["X_all"][src["tr_m"]], src["X_all"][src["va_m"]], tgt["X_all"][tgt["te_m"]],
        src["M_all"][src["tr_m"]], src["M_all"][src["va_m"]], tgt["M_all"][tgt["te_m"]],
        num_con=122, num_cat=0, seed=202700 + dev_seed,
        size_normal=1e-5, ratio_uniform=0.05,
    )
    _, _, s_tgt_unlab, _, _, c_tgt_unlab = _fit_transforms(
        tgt["X_all"][tgt["tr_m"]], tgt["X_all"][tgt["va_m"]], tgt["X_all"][tgt["te_m"]],
        tgt["M_all"][tgt["tr_m"]], tgt["M_all"][tgt["va_m"]], tgt["M_all"][tgt["te_m"]],
        num_con=122, num_cat=0, seed=202700 + dev_seed,
        size_normal=1e-5, ratio_uniform=0.05,
    )

    costs = np.array([REL_COST_MAP[p] for p in FOUR_PANELS], dtype=np.float32)
    tubes = np.array([TUBE_ML_MAP[p] for p in FOUR_PANELS], dtype=np.float32)
    meta = {
        "src_train_windows": int(src["tr_m"].sum()),
        "src_val_windows": int(src["va_m"].sum()),
        "tgt_unlabeled_dev_windows": int(tgt["tr_m"].sum()),
        "tgt_test_windows": int(tgt["te_m"].sum()),
        "tgt_test_hospitals": int(tgt["n_test_hosps"]),
        "src_event_rate": float(src["Y_all"][src["tr_m"]].float().mean().item()),
        "tgt_test_event_rate": float(tgt["Y_all"][tgt["te_m"]].float().mean().item()) if allow_test else -1.0,
    }
    t_split = CrossSystemTransferSplit(
        direction=key, source_label=src_lbl, target_label=tgt_lbl,
        num_free=99, num_total_features=122, panel_names=FOUR_PANELS,
        panel_groups=src["panel_groups"], panel_costs=costs, panel_tube_ml=tubes,
        X_src_train_std=s_tr, X_src_val_std=s_va,
        X_src_train_cdf=c_tr, X_src_val_cdf=c_va,
        M_src_train=src["M_all"][src["tr_m"]], M_src_val=src["M_all"][src["va_m"]],
        P_avail_src_train=src["P_all"][src["tr_m"]], P_avail_src_val=src["P_all"][src["va_m"]],
        y_src_train=src["Y_all"][src["tr_m"]], y_src_val=src["Y_all"][src["va_m"]],
        X_tgt_test_std=s_tgt_unlab if allow_test else None,
        X_tgt_test_cdf=c_tgt_unlab if allow_test else None,
        M_tgt_test=tgt["M_all"][tgt["te_m"]] if allow_test else None,
        P_avail_tgt_test=tgt["P_all"][tgt["te_m"]] if allow_test else None,
        y_tgt_test=tgt["Y_all"][tgt["te_m"]] if allow_test else None,
        tgt_cluster_idx=tgt["pat_clusters"] if allow_test else None,
        tgt_hosp_cluster_idx=tgt["hosp_clusters"] if allow_test else None,
        tgt_subgroups=tgt["subgroups"] if allow_test else None,
        metadata=meta,
    )
    if not allow_test:
        return t_split, None, None
    return t_split, s_tgt_raw, c_tgt_raw


# ==============================================================================
# Part C: SameStrong MNAR Adapters & Evaluator (`CausalMNARBenchmark`)
# ==============================================================================
class MNARDIMESameStrongAgent:
    """Thin scoring wrapper holding a frozen Stage-1 `DualScaleCrossResPredictor` and `DIMEValueNetSamePred`."""

    def __init__(self, predictor: DualScaleCrossResPredictor, vnet: DIMEValueNetSamePred, bm: CausalMNARBenchmark) -> None:
        self.predictor = predictor.eval()
        self.vnet = vnet.eval()
        self.bm = bm

    @torch.no_grad()
    def predict_proba(self, xs: torch.Tensor, xc: torch.Tensor, mf: torch.Tensor) -> torch.Tensor:
        return self.predictor.predict_proba(xs, xc, mf)

    @torch.no_grad()
    def score_groups(
        self,
        xs: torch.Tensor,
        xc: torch.Tensor,
        mf: torch.Tensor,
        gm_acq: torch.Tensor,
        gav: torch.Tensor,
        rem_steps: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del rem_steps
        el = (1.0 - gm_acq) * gav
        n = len(xs)
        out = torch.empty((n, self.bm.num_groups), device=xs.device)
        costs_t = torch.tensor(self.bm.costs, dtype=torch.float32, device=xs.device).unsqueeze(0)
        for s in range(0, n, 2048):
            e = min(s + 2048, n)
            raw = self.predictor.encode_raw(xs[s:e], xc[s:e], mf[s:e])
            lg, hf = self.predictor.forward_logits_and_feat(xs[s:e], xc[s:e], mf[s:e], calibrated=True)
            pr = F.softmax(lg, dim=-1)
            hp = -torch.sum(pr * torch.log(pr + log_eps), dim=-1, keepdim=True)
            out[s:e] = hp * self.vnet(raw, hf, pr, gm_acq[s:e]) / costs_t
        sm = torch.where(el > 0.5, out, torch.full_like(out, -1e9))
        return sm, sm.max(dim=1).values


def fit_dime_policy_mnar_110(
    predictor: DualScaleCrossResPredictor,
    bm: CausalMNARBenchmark,
    seed: int,
    device: torch.device,
) -> MNARDIMESameStrongAgent:
    """Train DIME CMI policy on the EXACT frozen observational `predictor` (`obs_pred`) for CausalMNARBenchmark."""
    torch.manual_seed(seed + 303)
    np.random.seed(seed + 303)
    xs_tr = bm.X_train_std.to(device)
    xc_tr = bm.X_train_cdf.to(device)
    md_tr = bm.M_train_obs.to(device)
    y_tr = bm.y_train.to(device)
    gav_tr = _avail_groups(md_tr, bm)

    xs_va = bm.X_val_std.to(device)
    xc_va = bm.X_val_cdf.to(device)
    md_va = bm.M_val_obs.to(device)
    y_va_np = bm.y_val.cpu().numpy()
    gav_va = _avail_groups(md_va, bm)

    n_tr, n_feat = xs_tr.shape
    ng = bm.num_groups
    costs_t = torch.tensor(bm.costs, dtype=torch.float32, device=device).unsqueeze(0)

    in_dim = predictor.raw_summary_dim + predictor.hidden_dim + 2 + ng
    vnet = DIMEValueNetSamePred(in_dim, ng, hidden_dim=256).to(device)
    opt = torch.optim.AdamW(vnet.parameters(), lr=8e-4, weight_decay=1e-4)

    with torch.no_grad():
        obs_tok_tr = torch.cat(
            [predictor.precompute_obs_tokens(xs_tr[i:i + 2048], xc_tr[i:i + 2048]) for i in range(0, n_tr, 2048)],
            dim=0,
        )

    @torch.no_grad()
    def eval_val_seq() -> float:
        ag = MNARDIMESameStrongAgent(predictor, vnet, bm)
        gm = torch.zeros((len(xs_va), ng), device=device)
        mf = _acq_to_feat_mask(gm, md_va, bm)
        vals = [float(roc_auc_score(y_va_np, ag.predict_proba(xs_va, xc_va, mf)[:, 1].cpu().numpy()))]
        for st in range(bm.max_budget):
            sc, _ = ag.score_groups(xs_va, xc_va, mf, gm, gav_va, rem_steps=bm.max_budget - st)
            el = (1.0 - gm) * gav_va
            he = el.max(dim=1, keepdim=True).values > 0.5
            sf = torch.where(he, sc, (1.0 - gm) * 1e-3 - gm * 1e9)
            gm.scatter_(1, sf.argmax(dim=1, keepdim=True), 1.0)
            mf = _acq_to_feat_mask(gm, md_va, bm)
            vals.append(float(roc_auc_score(y_va_np, ag.predict_proba(xs_va, xc_va, mf)[:, 1].cpu().numpy())))
        return float(sk_auc(np.arange(bm.max_budget + 1), np.asarray(vals)) / bm.max_budget)

    bsz = max(64, min(256, 4096 // max(1, ng)))
    steps_per_ep = min(90, max(30, n_tr // bsz))
    best_sc, best_st = -1e9, {k: v.detach().cpu().clone() for k, v in vnet.state_dict().items()}
    eps_sched = np.linspace(0.40, 0.05, 16)

    for ep, eps in enumerate(eps_sched, start=1):
        vnet.train()
        for _ in range(steps_per_ep):
            idx = torch.randint(0, n_tr, (bsz,), device=device)
            xs, xc, ot, y, md, gav = xs_tr[idx], xc_tr[idx], obs_tok_tr[idx], y_tr[idx], md_tr[idx], gav_tr[idx]
            gm = torch.zeros((len(idx), ng), device=device)
            opt.zero_grad(set_to_none=True)
            total_l = xs.new_tensor(0.0)
            steps = min(4, bm.max_budget)
            for _t in range(steps):
                mf = _acq_to_feat_mask(gm, md, bm)
                with torch.no_grad():
                    raw = predictor.encode_raw(xs, xc, mf)
                    lg, hf = predictor.forward_from_obs_tokens(ot, mf, calibrated=True)
                    pr = F.softmax(lg, dim=-1)
                    hp = -torch.sum(pr * torch.log(pr + log_eps), dim=-1, keepdim=True)
                    l_cur = F.cross_entropy(lg, y, reduction="none")
                pred_val = hp * vnet(raw, hf, pr, gm) / costs_t
                el = (1.0 - gm) * gav
                has_av = el.max(dim=-1, keepdim=True).values > 0.5
                with torch.no_grad():
                    c_max = F.one_hot(torch.where(el > 0.5, pred_val, torch.full_like(pred_val, -1e9)).argmax(dim=-1), ng).float()
                    rnd_el = torch.rand_like(pred_val) * el - 1e6 * (1.0 - el)
                    c_rnd = F.one_hot(rnd_el.argmax(dim=-1), ng).float()
                    ch = torch.bernoulli(torch.full((len(idx), 1), 1.0 - float(eps), device=device))
                    g_pick = (ch * c_max + (1.0 - ch) * c_rnd) * has_av.float() * el
                    gm_next = torch.max(gm, g_pick)
                    mf_next = _acq_to_feat_mask(gm_next, md, bm)
                    lg_n, _ = predictor.forward_from_obs_tokens(ot, mf_next, calibrated=True)
                    l_nxt = F.cross_entropy(lg_n, y, reduction="none")
                    target_gain = ((l_cur - l_nxt).detach() * has_av.squeeze(-1).float())
                loss_t = ((((pred_val * g_pick).sum(dim=-1) - target_gain) ** 2) * has_av.squeeze(-1).float()).sum() / has_av.sum().clamp_min(1.0)
                total_l = total_l + loss_t / float(steps)
                gm = gm_next
            total_l.backward()
            torch.nn.utils.clip_grad_norm_(vnet.parameters(), 5.0)
            opt.step()

        if ep >= 4 and (ep % 2 == 0 or ep == len(eps_sched)):
            vnet.eval()
            vsc = eval_val_seq()
            if vsc > best_sc + 1e-5:
                best_sc = vsc
                best_st = {k: v.detach().cpu().clone() for k, v in vnet.state_dict().items()}

    vnet.load_state_dict(best_st)
    vnet.eval()
    return MNARDIMESameStrongAgent(predictor, vnet, bm)


def fit_libra_on_policy_mnar_110(
    predictor: DualScaleCrossResPredictor,
    bm: CausalMNARBenchmark,
    seed: int,
    device: torch.device,
) -> SimLIBRAAgent:
    """Train LIBRA PolicyNet on frozen Stage-1 `obs_pred` using true multi-step on-policy rollouts + pbar deconfounding + Double-Q."""
    torch.manual_seed(seed + 444)
    np.random.seed(seed + 444)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 444)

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
            mfn,
            calibrated=True,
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

    bsz = max(24, min(96, 2400 // max(1, ng)))
    epochs = 36
    steps_per_ep = min(90, max(35, n_tr // bsz))
    opt = torch.optim.AdamW(policy_net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    def _compute_loss(xs, xc, ot, md, gav, gm_acq, k_rem, ep_num: int, train_mode: bool):
        b = len(xs)
        with torch.no_grad():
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

            _, qk_on = policy_net(raw_next, hf_next, p_next.reshape(b * ng, 2), gm_next.reshape(b * ng, ng), rem_steps=k_next)
            _, qk_tn = target_net(raw_next, hf_next, p_next.reshape(b * ng, 2), gm_next.reshape(b * ng, ng), rem_steps=k_next)
            el_next = (1.0 - gm_next) * gav.unsqueeze(1)
            he_next = el_next.max(dim=-1).values > 0.5
            a_star = torch.where(el_next > 0.5, qk_on.view(b, ng, ng), torch.full((b, ng, ng), -1e9, device=device)).argmax(dim=-1, keepdim=True)
            max_qn = torch.where(he_next, qk_tn.view(b, ng, ng).gather(-1, a_star).squeeze(-1), torch.zeros((b, ng), device=device))

        elig_cur = (1.0 - gm_acq) * gav
        denom = elig_cur.sum().clamp_min(1.0)
        pred_u1, pred_qk, log_pbar = policy_net.forward_with_pbar(raw_cur, hf_cur, p_cur, gm_acq, rem_steps=k_rem)
        l_pbar = (-(p_next.detach() * log_pbar).sum(dim=-1) * elig_cur).sum() / denom

        with torch.no_grad():
            if ep_num >= 4:
                _, _, log_pb_ref = target_net.forward_with_pbar(raw_cur, hf_cur, p_cur, gm_acq, rem_steps=k_rem)
                p_base = log_pb_ref.exp()
            else:
                p_base = p_cur.unsqueeze(1).expand_as(p_next)
            r_1step = (inf_gen.compute(p_next, p_base, mode="one_step") / costs_t.unsqueeze(0)) * gav
            r_traj = (inf_gen.compute(p_next, p_base, mode="trajectory") / costs_t.unsqueeze(0)) * gav
            kf = k_rem.float().unsqueeze(1)
            y_qk = torch.where((k_rem == 1).view(b, 1), 0.5 * r_traj, ((kf - 0.5) / kf) * r_traj + ((kf - 1.0) / kf) * (max_qn * gav))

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
    eps_sched = np.linspace(0.35, 0.05, epochs)

    for ep in range(1, epochs + 1):
        eps_ep = float(eps_sched[ep - 1])
        for _ in range(steps_per_ep):
            idx = torch.randint(0, n_tr, (bsz,), device=device)
            xs, xc, ot, md, gav = xs_tr[idx], xc_tr[idx], obs_tok_tr[idx], md_tr[idx], gav_tr[idx]

            # Rollout true on-policy trajectory up to min(max_budget - 1, 3) steps (subsampling 1 state per trajectory + step-0 + random mask)
            policy_net.eval()
            with torch.no_grad():
                n_on = bsz // 2
                gm_on = torch.zeros((n_on, ng), device=device)
                t_stop = int(torch.randint(0, min(bm.max_budget, 4), (1,)).item())
                for st in range(t_stop):
                    mf_st = gm_to_mf(gm_on, md[:n_on])
                    raw_st = predictor.encode_raw(xs[:n_on], xc[:n_on], mf_st)
                    lg_st, hf_st = predictor.forward_from_obs_tokens(ot[:n_on], mf_st, calibrated=True)
                    p_st = F.softmax(lg_st, dim=-1)
                    _, qk_st = policy_net(raw_st, hf_st, p_st, gm_on, rem_steps=max(1, bm.max_budget - st))
                    el_st = (1.0 - gm_on) * gav[:n_on]
                    has_av = el_st.max(dim=-1, keepdim=True).values > 0.5
                    act_g = F.one_hot(torch.where(el_st > 0.5, qk_st, torch.full_like(qk_st, -1e9)).argmax(dim=-1), ng).float()
                    act_r = F.one_hot((torch.rand_like(qk_st) * el_st - 1e6 * (1.0 - el_st)).argmax(dim=-1), ng).float()
                    ug = torch.bernoulli(torch.full((n_on, 1), 1.0 - eps_ep, device=device))
                    gm_on = torch.maximum(gm_on, (ug * act_g + (1.0 - ug) * act_r) * has_av.float()) * gav[:n_on]

                gm_rand = _sample_masks(gav[n_on:], bm.max_budget, device)
                gm_acq = torch.cat([gm_on, gm_rand], dim=0)
                k_rem = torch.randint(1, bm.max_budget + 1, (bsz,), device=device)
                k_rem[:n_on] = max(1, bm.max_budget - t_stop)

            policy_net.train()
            loss_q = _compute_loss(xs, xc, ot, md, gav, gm_acq, k_rem, ep, train_mode=True)
            opt.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 5.0)
            opt.step()
            with torch.no_grad():
                for pt, pp in zip(target_net.parameters(), policy_net.parameters()):
                    pt.data.mul_(0.90).add_(pp.data, alpha=0.10)
        sched.step()

        if ep >= 10 and (ep % 2 == 0 or ep == epochs):
            policy_net.eval()
            with torch.no_grad():
                gm_v = _sample_masks(gav_va[:val_bsz], bm.max_budget, device)
                k_v = torch.randint(1, bm.max_budget + 1, (val_bsz,), device=device)
                v_loss = _compute_loss(xs_va[:val_bsz], xc_va[:val_bsz], obs_tok_va[:val_bsz], md_va[:val_bsz], gav_va[:val_bsz], gm_v, k_v, ep, train_mode=False)
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_st = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}

    policy_net.load_state_dict(best_st)
    policy_net.eval()
    return SimLIBRAAgent(predictor, policy_net, bm)


@torch.no_grad()
def evaluate_same_strong_mnar_worlds(
    method: str,
    agent,
    clean_ref: DualScaleCrossResPredictor,
    bm: CausalMNARBenchmark,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate a SameStrong MNAR agent (`predict_proba` + `score_groups`) across World A (Obs) and World B (`do(acquire)`).

    Includes `worldA_obs_k0` & `worldB_do_own_k0` for verifying exact B=0 Stage-1 predictor parity `< 1e-12`.
    """
    xs_o, xc_o, md_o = bm.X_test_obs_std.to(device), bm.X_test_obs_cdf.to(device), bm.M_test_obs.to(device)
    gav_o = _avail_groups(md_o, bm)
    xs_t, xc_t, md_do = bm.X_test_true_std.to(device), bm.X_test_true_cdf.to(device), bm.M_test_do.to(device)
    gav_do = _avail_groups(md_do, bm)
    xs_clean_t, xc_clean_t = bm.X_clean_test_std.to(device), bm.X_clean_test_cdf.to(device)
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
            return agent.predict_proba(xs, xc, m_feat)[:, 1].cpu().numpy()

        k0_auroc = float(roc_auc_score(y_np, eval_probs(mf)))
        auroc_curve = [k0_auroc]
        auprc_curve = [float(average_precision_score(y_np, eval_probs(mf)))]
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
            pr = eval_probs(mf)
            auroc_curve.append(float(roc_auc_score(y_np, pr)))
            auprc_curve.append(float(average_precision_score(y_np, pr)))

        picks_arr = np.stack(picks_list, axis=1)
        seq_auc = float(sk_auc(np.arange(bm.max_budget + 1), np.asarray(auroc_curve)) / bm.max_budget)
        e5 = min(5, bm.max_budget)
        diag_rate_k1 = float(100.0 * np.mean(np.isin(picks_arr[:, 0], list(diag_set))))
        spur_rate_k1 = float(100.0 * np.mean(np.isin(picks_arr[:, 0], list(spur_set))))
        spur_rate_early5 = float(100.0 * np.mean(np.isin(picks_arr[:, :e5], list(spur_set))))
        diag_rate_all = float(100.0 * np.mean(np.isin(picks_arr, list(diag_set))))
        spur_rate_all = float(100.0 * np.mean(np.isin(picks_arr, list(spur_set))))

        gen_q = torch.Generator(device="cpu").manual_seed(9000 + bm.seed)
        mg_base = torch.zeros((len(xs), ng), device=device)
        if ng >= 4:
            rnd = torch.rand((len(xs), ng), generator=gen_q).to(device) * gav - 10.0 * (1.0 - gav)
            has_i = gav.max(dim=1).values > 0.5
            mg_base.scatter_(1, rnd.argmax(dim=1, keepdim=True), has_i.float().unsqueeze(1))
        mf_b = _acq_to_feat_mask(mg_base, md, bm)
        sc_q, prio = agent.score_groups(xs, xc, mf_b, mg_base, gav, rem_steps=1)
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
            "auroc_k0": k0_auroc,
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
    w_b_own = rollout_world(xs_t, xc_t, md_do, gav_do, eval_clean=False)

    out = {"method_tag": method}
    for k, v in w_a.items():
        out[f"worldA_obs_{k}"] = v
    for k, v in w_b.items():
        out[f"worldB_do_clean_{k}"] = v
    for k in ("auroc_k0", "seq_auc", "auroc_k1", "auroc_k_final", "q50_auroc"):
        out[f"worldB_do_own_{k}"] = w_b_own[k]
    return out
