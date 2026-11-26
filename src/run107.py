"""Experiment 107 Runner: Clinical Same-Predictor Decoupling, Zero-Shot Transfer, Cost Sensitivity & Routing Interpretability.

Executes sequentially (one cohort at a time, explicit gc/cuda cache release):
  - Part A Track 1 (`SameStrong`): ALL 4 clinical tasks x 5 seeds x 6 budgets x 7 policies on the
    EXACT SAME frozen Stage-1 DualScaleCrossResPredictor (`B=0.0` exact parity `< 1e-12`).
  - Part C (`Cost Sensitivity` & `ROUTING_MECHANISM.csv`): evaluated in-memory on `eicu_multicenter`
    and `mimic_cvicu` while Track-1 models & test tensors are loaded.
  - Part A Track 2 (`SameFixedMLP`): `eicu_multicenter` & `mimic_cvicu` x 5 seeds x 6 budgets x 5 policies
    on the EXACT SAME frozen FixedMLP (`B=0.0` exact parity `< 1e-12`).
  - Part B (`Zero-Shot Cross-System Transfer`): `mimic_to_eicu` (Boston -> 14 External US Hospitals) and
    `eicu_to_mimic` (61 Source US Hospitals -> Boston) across 5 seeds x 5 budgets, with strict
    zero-label target standardization & source-only validation calibrators.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP100_DIR = ROOT / "experiments" / "100_scope_public_benchmarks"
EXP106_DIR = ROOT / "experiments" / "106_libra_tricohort_nmi"
for _p in (str(HERE), str(EXP100_DIR), str(EXP106_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines100 import OfficialBaselinePolicy, SamePredictorCounterfactualPolicy  # noqa: E402
from dataset106 import ClinicalCohortSplit, load_clinical_task  # noqa: E402
from datasets100 import BenchmarkSplit  # noqa: E402
from models.constants import log_eps  # noqa: E402
from models106 import (  # noqa: E402
    PostHocTemperatureCalibrator,
    eval_clinical_metrics,
    fit_all_clinical_baselines,
    fit_clinical_libra,
    panel_mask_to_feat_mask,
)
from run106 import allocate_cohort_budget, cluster_bootstrap_diff  # noqa: E402
from samepred_models107 import (  # noqa: E402
    AACOCounterfactualSameStrong,
    compute_greedy_static_panel_order,
    fit_dime_policy_same_strong,
    fit_frozen_fixed_mlp,
    fit_libra_policy_on_frozen_fixed,
    fit_libra_policy_on_frozen_predictor,
    fit_stage1_strong_predictor,
)
from transfer_data107 import get_lactate_recency_test_masks, load_harmonized_transfer_task  # noqa: E402

RUNTIME_107 = Path(str(Path(os.environ.get("LIBRA_OUTPUT_DIR", "outputs")) / "107_libra_clinical_decoupling_and_transfer"))

CLINICAL_TASKS = ("fuwai_decompensation", "fuwai_aki_6_72h", "mimic_cvicu", "eicu_multicenter")
TRACK2_TASKS = ("eicu_multicenter", "mimic_cvicu")
TRANSFER_DIRS = ("mimic_to_eicu", "eicu_to_mimic")
SEEDS = (0, 1, 2, 3, 4)
BUDGETS = (0.00, 0.50, 0.75, 1.00, 1.50, 2.00)
TRANSFER_BUDGETS = (0.00, 0.50, 1.00, 1.50, 2.00)

SAME_STRONG_METHODS = (
    "Random_SameStrong",
    "Routine_BloodGas_SameStrong",
    "Routine_ChemRenal_SameStrong",
    "GreedyStatic_SameStrong",
    "DIME_Policy_SameStrong",
    "AACO_kNN_SameStrong",
    "LIBRA_Policy_SameStrong",
)
SAME_FIXED_METHODS = (
    "Random_SameFixed",
    "Routine_BloodGas_SameFixed",
    "GreedyStatic_SameFixed",
    "AACO_kNN_SameFixed",
    "LIBRA_Policy_SameFixed",
)
TRANSFER_METHODS = (
    "FixedMLP",
    "SEFA",
    "DIME",
    "GDFS",
    "Routine_BloodGas_SameStrong",
    "AACO_kNN_SameStrong",
    "LIBRA_Policy_SameStrong",
    "LIBRA",
)


def write_seal107() -> dict[str, str]:
    files = ("transfer_data107.py", "samepred_models107.py", "run107.py", "verify107.py")
    hashes = {fn: hashlib.sha256((HERE / fn).read_bytes()).hexdigest() for fn in files}
    seal_path = HERE / "SEAL107.json"
    if not seal_path.exists():
        seal_path.write_text(
            json.dumps(
                {
                    "experiment": "107_libra_clinical_decoupling_and_transfer",
                    "clinical_tasks": list(CLINICAL_TASKS),
                    "track2_tasks": list(TRACK2_TASKS),
                    "transfer_directions": list(TRANSFER_DIRS),
                    "seeds": list(SEEDS),
                    "budgets": list(BUDGETS),
                    "same_strong_methods": list(SAME_STRONG_METHODS),
                    "same_fixed_methods": list(SAME_FIXED_METHODS),
                    "transfer_methods": list(TRANSFER_METHODS),
                    "sha256": hashes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return hashes


# ------------------------------------------------------------------------------
# Unified Decoupled Policy Scoring & Cohort Allocation Helpers
# ------------------------------------------------------------------------------
@torch.no_grad()
def _score_same_strong(
    method: str,
    predictor,
    extras: dict,
    xs: torch.Tensor,
    xc: torch.Tensor,
    md: torch.Tensor,
    pm_acq: torch.Tensor,
    pm_avail: torch.Tensor,
    split,
    rem_steps: int,
    cost_override: np.ndarray | None = None,
) -> torch.Tensor:
    device = xs.device
    n_rows = len(xs)
    n_pan = len(split.panel_groups)
    elig = (1.0 - pm_acq) * pm_avail
    orig_c = torch.tensor(split.panel_costs, dtype=torch.float32, device=device).unsqueeze(0)
    eff_c = torch.tensor(cost_override if cost_override is not None else split.panel_costs, dtype=torch.float32, device=device).unsqueeze(0)
    ratio = orig_c / eff_c

    if method == "Random_SameStrong":
        rp = extras["rand_prio"]
        return torch.where(elig > 0.5, rp, torch.full_like(rp, -1e9))

    if method == "LIBRA_Policy_SameStrong":
        sc = extras["libra_agent"].score_panels(xs, xc, md, pm_acq, pm_avail, rem_steps=rem_steps)
        return torch.where(elig > 0.5, sc * ratio, torch.full_like(sc, -1e9))

    if method == "AACO_kNN_SameStrong":
        sc = extras["aaco_strong"].score_panels(xs, xc, md, pm_acq, pm_avail)
        return torch.where(elig > 0.5, sc * ratio, torch.full_like(sc, -1e9))

    mf_cur = panel_mask_to_feat_mask(pm_acq, md, split.num_free, split.panel_groups)

    if method == "DIME_Policy_SameStrong":
        vnet = extras["dime_vnet"]
        out = torch.empty((n_rows, n_pan), device=device)
        for s in range(0, n_rows, 2048):
            e = min(s + 2048, n_rows)
            raw = predictor.encode_raw(xs[s:e], xc[s:e], mf_cur[s:e])
            lg, hf = predictor.forward_logits_and_feat(xs[s:e], xc[s:e], mf_cur[s:e], calibrated=True)
            pr = F.softmax(lg, dim=-1)
            hp = -torch.sum(pr * torch.log(pr + log_eps), dim=-1, keepdim=True)
            out[s:e] = hp * vnet(raw, hf, pr, pm_acq[s:e]) / eff_c
        return torch.where(elig > 0.5, out, torch.full_like(out, -1e9))

    # Static order + frozen strong predictor entropy triage
    probs = predictor.predict_proba(xs, xc, mf_cur)
    ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1, keepdim=True)
    if method == "GreedyStatic_SameStrong":
        ord_s = extras["greedy_scores"].unsqueeze(0)
    elif method == "Routine_BloodGas_SameStrong":
        ord_s = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0][:n_pan]], device=device)
    elif method == "Routine_ChemRenal_SameStrong":
        ord_s = torch.tensor([[4.0, 3.0, 5.0, 2.0, 1.0][:n_pan]], device=device)
    else:
        raise ValueError(f"Unknown SameStrong method {method!r}")

    cand = torch.where(elig > 0.5, ord_s.expand(n_rows, -1), torch.full((n_rows, n_pan), -1e9, device=device))
    top_p = cand.argmax(dim=1)
    oh = F.one_hot(top_p, n_pan).float() * elig
    return torch.where(oh > 0.5, ent / eff_c, torch.full((n_rows, n_pan), -1e9, device=device))


@torch.no_grad()
def _score_same_fixed(
    method: str,
    fixed_m,
    extras: dict,
    xs: torch.Tensor,
    xc: torch.Tensor,
    md: torch.Tensor,
    pm_acq: torch.Tensor,
    pm_avail: torch.Tensor,
    split,
    rem_steps: int,
) -> torch.Tensor:
    device = xs.device
    n_rows = len(xs)
    n_pan = len(split.panel_groups)
    elig = (1.0 - pm_acq) * pm_avail
    costs_t = torch.tensor(split.panel_costs, dtype=torch.float32, device=device).unsqueeze(0)

    if method == "Random_SameFixed":
        rp = extras["rand_prio"]
        return torch.where(elig > 0.5, rp, torch.full_like(rp, -1e9))

    mf_cur = panel_mask_to_feat_mask(pm_acq, md, split.num_free, split.panel_groups)

    if method == "LIBRA_Policy_SameFixed":
        pnet = extras["libra_pnet"]
        rk = min(max(1, int(rem_steps)), n_pan)
        out = torch.empty((n_rows, n_pan), device=device)
        for s in range(0, n_rows, 2048):
            e = min(s + 2048, n_rows)
            inp = fixed_m.input_layer(xs[s:e], mf_cur[s:e])
            pr = F.softmax(fixed_m.predictor(inp), dim=-1)
            u1, qk = pnet(inp, inp[:, :0], pr, pm_acq[s:e], rem_steps=rk)
            out[s:e] = u1 if rk == 1 else qk
        return torch.where(elig > 0.5, out, torch.full_like(out, -1e9))

    if method == "AACO_kNN_SameFixed":
        aaco = extras["aaco_fixed"]
        mg_acq_all = torch.cat([torch.ones((n_rows, 1), device=device), pm_acq], dim=1)
        mg_av_all = torch.cat([torch.ones((n_rows, 1), device=device), pm_avail], dim=1)
        sc_all, _ = aaco.score_groups(xs, xc, mf_cur, mg_acq_all, mg_av_all, rem_steps=rem_steps)
        s_p = sc_all[:, 1:]
        return torch.where(elig > 0.5, s_p, torch.full_like(s_p, -1e9))

    probs = torch.cat([fixed_m.predict(xs[i:i + 2048], mf_cur[i:i + 2048]) for i in range(0, n_rows, 2048)], dim=0)
    ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1, keepdim=True)
    if method == "GreedyStatic_SameFixed":
        ord_s = extras["greedy_scores"].unsqueeze(0)
    elif method == "Routine_BloodGas_SameFixed":
        ord_s = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0][:n_pan]], device=device)
    else:
        raise ValueError(f"Unknown SameFixed method {method!r}")
    cand = torch.where(elig > 0.5, ord_s.expand(n_rows, -1), torch.full((n_rows, n_pan), -1e9, device=device))
    top_p = cand.argmax(dim=1)
    oh = F.one_hot(top_p, n_pan).float() * elig
    return torch.where(oh > 0.5, ent / costs_t, torch.full((n_rows, n_pan), -1e9, device=device))


@torch.no_grad()
def _allocate_same_pred(
    score_fn,
    pred_fn,
    method: str,
    xs: torch.Tensor,
    xc: torch.Tensor,
    md: torch.Tensor,
    pm_avail: torch.Tensor,
    split,
    budget_per_window: float,
    calibrator: PostHocTemperatureCalibrator | None = None,
    stage0_cache: dict[tuple[str, int], torch.Tensor] | None = None,
    cost_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Allocate budget using ANY decoupled policy. Returns (cal_probs, raw_probs, pm_final, cost, blood_ml, latency_ms)."""
    device = xs.device
    n_rows = len(xs)
    n_pan = len(split.panel_groups)
    costs_np = cost_override if cost_override is not None else split.panel_costs
    tubes_np = split.panel_tube_ml
    total_cap = float(budget_per_window * n_rows)
    pm_acq = torch.zeros((n_rows, n_pan), device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    if budget_per_window > 1e-9:
        stages = [0.55 * total_cap, total_cap] if budget_per_window >= 0.75 else [total_cap]
        spent = 0.0
        min_step_c = float(np.min(costs_np)) - 1e-4
        for st_idx, cap_target in enumerate(stages):
            rem = 2 if (len(stages) == 2 and st_idx == 0) else 1
            if st_idx == 0 and stage0_cache is not None and cost_override is None:
                ck = (method, rem)
                if ck not in stage0_cache:
                    stage0_cache[ck] = score_fn(method, xs, xc, md, pm_acq, pm_avail, rem, cost_override)
                s_p = stage0_cache[ck]
            else:
                changed = pm_acq.sum(dim=1) > 0.5
                if st_idx == 1 and stage0_cache is not None and cost_override is None and (method, 1) in stage0_cache and "LIBRA" not in method:
                    s_p = stage0_cache[(method, 1)].clone()
                    if changed.any():
                        ci = torch.nonzero(changed, as_tuple=False).squeeze(1)
                        s_p[ci] = score_fn(method, xs[ci], xc[ci], md[ci], pm_acq[ci], pm_avail[ci], 1, cost_override)
                else:
                    s_p = score_fn(method, xs, xc, md, pm_acq, pm_avail, rem, cost_override)

            bsc, bg = s_p.max(dim=1)
            sc_np = bsc.detach().cpu().numpy()
            g_np = bg.detach().cpu().numpy()
            pm_np = pm_acq.detach().cpu().numpy()
            for ri in np.argsort(-sc_np):
                if sc_np[ri] < -1e8:
                    break
                g = int(g_np[ri])
                c = float(costs_np[g])
                if spent + c <= cap_target + 1e-6:
                    pm_np[ri, g] = 1.0
                    spent += c
                if spent > cap_target - min_step_c:
                    break
            pm_acq = torch.from_numpy(pm_np).to(device)

    mf_final = panel_mask_to_feat_mask(pm_acq, md, split.num_free, split.panel_groups)
    raw_probs = pred_fn(xs, xc, mf_final)
    if device.type == "cuda":
        torch.cuda.synchronize()
    lat_ms = float((time.perf_counter() - t0) * 1000.0)

    probs = calibrator.transform(raw_probs) if calibrator is not None else raw_probs
    pm_final = pm_acq.detach().cpu().numpy()
    real_cost = float((pm_final * costs_np[None, :]).sum() / n_rows)
    real_ml = float((pm_final * tubes_np[None, :]).sum() / n_rows)
    return probs, raw_probs, pm_final, real_cost, real_ml, lat_ms


# ------------------------------------------------------------------------------
# Part A Track 1 (+ Part C on eICU & MIMIC)
# ------------------------------------------------------------------------------
def run_part_a_and_c_same_strong(task_name: str, device: torch.device) -> dict:
    done_path = RUNTIME_107 / f"same_strong_{task_name}.json"
    cost_cache = RUNTIME_107 / f"cost_sens_{task_name}.json"
    mech_cache = RUNTIME_107 / f"routing_mech_{task_name}.json"
    need_part_c = task_name in ("eicu_multicenter", "mimic_cvicu")
    if done_path.exists() and (not need_part_c or (cost_cache.exists() and mech_cache.exists())):
        print(f"[Run107] Reusing completed SameStrong ({task_name})", flush=True)
        return {
            "main": json.loads(done_path.read_text(encoding="utf-8")),
            "cost_rows": json.loads(cost_cache.read_text(encoding="utf-8")) if need_part_c else [],
            "mech_rows": json.loads(mech_cache.read_text(encoding="utf-8")) if need_part_c else [],
        }

    RUNTIME_107.mkdir(parents=True, exist_ok=True)
    split_ref = load_clinical_task(task_name, dev_seed=0, allow_test=True)
    md_te = split_ref.M_test.to(device)
    pav_te = split_ref.P_avail_test.to(device)
    y_te_np = split_ref.y_test.cpu().numpy()
    pat_cl = split_ref.test_cluster_idx
    hosp_cl = split_ref.test_hosp_cluster_idx
    n_te = len(y_te_np)
    n_pan = len(split_ref.panel_groups)

    per_seed_rows: list[dict] = []
    ens_b100: dict[str, list[np.ndarray]] = {m: [] for m in SAME_STRONG_METHODS}
    ens_b0: list[np.ndarray] = []
    max_b0_parity_err = 0.0
    cost_rows: list[dict] = []
    libra_b100_pms: list[np.ndarray] = []
    libra_b100_probs: list[np.ndarray] = []

    print(f"\n=== Part A Track 1 (SameStrong Decoupled): {task_name.upper()} (Test N={n_te}) ===", flush=True)
    for seed in SEEDS:
        t_s = time.time()
        m_seed = 202700 + 131 * seed
        split = load_clinical_task(task_name, dev_seed=seed, allow_test=True)
        xs_va, xc_va = split.X_val_std.to(device), split.X_val_cdf.to(device)
        md_va, pav_va = split.M_val.to(device), split.P_avail_val.to(device)
        y_va_np = split.y_val.cpu().numpy()
        xs_te, xc_te = split.X_test_std.to(device), split.X_test_cdf.to(device)

        predictor = fit_stage1_strong_predictor(split, seed=m_seed, device=device)
        def pred_fn(xs, xc, mf):
            return predictor.predict_proba(xs, xc, mf)[:, 1].cpu().numpy()

        greedy_sc = compute_greedy_static_panel_order(
            pred_fn, split.X_train_std.to(device), split.X_train_cdf.to(device),
            split.M_train.to(device), split.P_avail_train.to(device), split.y_train.numpy(), split,
        )
        dime_vnet = fit_dime_policy_same_strong(predictor, split, seed=m_seed, device=device)
        aaco_strong = AACOCounterfactualSameStrong(predictor, split, seed=m_seed, max_ref=4096, k_neighbors=20)
        libra_agent = fit_libra_policy_on_frozen_predictor(predictor, split, seed=m_seed, device=device, deconfound=True)

        rng_va = np.random.default_rng(10700 + seed)
        rng_te = np.random.default_rng(20700 + seed)
        extras_va = {
            "greedy_scores": greedy_sc, "dime_vnet": dime_vnet, "aaco_strong": aaco_strong,
            "libra_agent": libra_agent, "rand_prio": torch.from_numpy(rng_va.random((len(y_va_np), n_pan)).astype(np.float32)).to(device),
        }
        extras_te = {
            "greedy_scores": greedy_sc, "dime_vnet": dime_vnet, "aaco_strong": aaco_strong,
            "libra_agent": libra_agent, "rand_prio": torch.from_numpy(rng_te.random((n_te, n_pan)).astype(np.float32)).to(device),
        }

        def make_sfn(ex):
            def _s(m, x_s, x_c, md, pma, pmav, rem, c_ov):
                return _score_same_strong(m, predictor, ex, x_s, x_c, md, pma, pmav, split, rem, cost_override=c_ov)
            return _s

        calibrators: dict[str, PostHocTemperatureCalibrator] = {}
        val_cache: dict[tuple[str, int], torch.Tensor] = {}
        sfn_va = make_sfn(extras_va)
        for m in SAME_STRONG_METHODS:
            p_v_raw, _, _, _, _, _ = _allocate_same_pred(
                sfn_va, pred_fn, m, xs_va, xc_va, md_va, pav_va, split, 1.00, calibrator=None, stage0_cache=val_cache
            )
            calibrators[m] = PostHocTemperatureCalibrator.fit_on_val(p_v_raw, y_va_np)

        test_cache: dict[tuple[str, int], torch.Tensor] = {}
        sfn_te = make_sfn(extras_te)
        b0_auroc_ref: float | None = None
        b0_auprc_ref: float | None = None
        b0_raw_ref: np.ndarray | None = None

        b0_by_method: dict[str, tuple[float, float]] = {}
        for B in BUDGETS:
            for m in SAME_STRONG_METHODS:
                p_te, p_raw, pm_te, r_cost, r_ml, lat_ms = _allocate_same_pred(
                    sfn_te, pred_fn, m, xs_te, xc_te, md_te, pav_te, split, B,
                    calibrator=calibrators[m], stage0_cache=test_cache if B >= 0.75 else None,
                )
                met = eval_clinical_metrics(p_te, y_te_np)
                if abs(B) < 1e-9:
                    b0_by_method[m] = (met["auroc"], met["auprc"])
                    if b0_raw_ref is None:
                        b0_raw_ref, b0_auroc_ref, b0_auprc_ref = p_raw, met["auroc"], met["auprc"]
                        ens_b0.append(p_te)
                    else:
                        d_raw = float(np.max(np.abs(p_raw - b0_raw_ref)))
                        d_auc = abs(met["auroc"] - b0_auroc_ref)
                        d_prc = abs(met["auprc"] - b0_auprc_ref)
                        max_b0_parity_err = max(max_b0_parity_err, d_raw, d_auc, d_prc)
                        assert max(d_raw, d_auc, d_prc) < 1e-12, f"B=0.0 parity violated for {m}: {d_raw}, {d_auc}, {d_prc}"
                a0, p0 = b0_by_method[m]
                per_seed_rows.append({
                    "task": task_name, "seed": seed, "budget": B, "method": m,
                    "realized_cost": r_cost, "realized_blood_ml": r_ml, "latency_ms": lat_ms,
                    **met,
                    "pure_acq_gain_auroc": met["auroc"] - a0,
                    "pure_acq_gain_auprc": met["auprc"] - p0,
                    "b0_parity_err": float(max_b0_parity_err) if abs(B) < 1e-9 else 0.0,
                })
                if abs(B - 1.00) < 1e-9:
                    ens_b100[m].append(p_te)
                    if m == "LIBRA_Policy_SameStrong":
                        libra_b100_pms.append(pm_te)
                        libra_b100_probs.append(p_te)

        # Part C: Cost-Sensitivity Stress Test (on eICU & MIMIC right here!)
        if need_part_c:
            phleb_norm = split.panel_tube_ml / float(np.mean(split.panel_tube_ml))
            regimes = [
                ("Default_Clinical", split.panel_costs),
                ("Uniform_Equal", np.ones_like(split.panel_costs)),
                ("Phlebotomy_mL", phleb_norm.astype(np.float32)),
            ]
            for reg_name, c_vec in regimes:
                # Recompute GreedyStatic order strictly under c_vec (orig greedy was for default costs)
                extras_te["greedy_scores"] = compute_greedy_static_panel_order(
                    pred_fn, split.X_train_std.to(device), split.X_train_cdf.to(device),
                    split.M_train.to(device), split.P_avail_train.to(device), split.y_train.numpy(),
                    type("_S", (), {"panel_groups": split.panel_groups, "num_free": split.num_free, "panel_costs": c_vec})(),
                )
                for cm in ("Routine_BloodGas_SameStrong", "GreedyStatic_SameStrong", "DIME_Policy_SameStrong", "AACO_kNN_SameStrong", "LIBRA_Policy_SameStrong"):
                    c_ov = None if reg_name == "Default_Clinical" else c_vec
                    p_c, _, pm_c, rc_c, ml_c, _ = _allocate_same_pred(
                        sfn_te, pred_fn, cm, xs_te, xc_te, md_te, pav_te, split, 1.00,
                        calibrator=calibrators[cm], stage0_cache=None, cost_override=c_ov,
                    )
                    mc = eval_clinical_metrics(p_c, y_te_np)
                    sh = pm_c.mean(axis=0)
                    cost_rows.append({
                        "task": task_name, "regime": reg_name, "seed": seed, "method": cm,
                        "realized_cost": rc_c, "realized_blood_ml": ml_c, **mc,
                        **{f"share_{pn}": float(sh[pi]) for pi, pn in enumerate(split.panel_names)},
                    })

        r_lib = next(r for r in reversed(per_seed_rows) if r["seed"] == seed and abs(r["budget"] - 1.0) < 1e-9 and r["method"] == "LIBRA_Policy_SameStrong")
        r_rbg = next(r for r in reversed(per_seed_rows) if r["seed"] == seed and abs(r["budget"] - 1.0) < 1e-9 and r["method"] == "Routine_BloodGas_SameStrong")
        r_aac = next(r for r in reversed(per_seed_rows) if r["seed"] == seed and abs(r["budget"] - 1.0) < 1e-9 and r["method"] == "AACO_kNN_SameStrong")
        r_rnd = next(r for r in reversed(per_seed_rows) if r["seed"] == seed and abs(r["budget"] - 1.0) < 1e-9 and r["method"] == "Random_SameStrong")
        print(
            f"  [{task_name:20s} s={seed}] B=1.00 LIBRA_Pol={r_lib['auroc']:.4f}/{r_lib['auprc']:.4f} (+{100*r_lib['pure_acq_gain_auroc']:.2f}pp) | "
            f"AACO={r_aac['auroc']:.4f} RoutineBG={r_rbg['auroc']:.4f} Random={r_rnd['auroc']:.4f} [{time.time()-t_s:.1f}s]",
            flush=True,
        )
        del split, predictor, greedy_sc, dime_vnet, aaco_strong, libra_agent, extras_va, extras_te
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ens_p = {m: np.mean(np.stack(ens_b100[m], axis=0), axis=0) for m in SAME_STRONG_METHODS}
    p_b0_ens = np.mean(np.stack(ens_b0, axis=0), axis=0)
    m0_ens = eval_clinical_metrics(p_b0_ens, y_te_np)

    ens_rows = []
    for m in SAME_STRONG_METHODS:
        me = eval_clinical_metrics(ens_p[m], y_te_np)
        boot_p = cluster_bootstrap_diff(y_te_np, ens_p["LIBRA_Policy_SameStrong"], ens_p[m], pat_cl, 1000, 2026) if m != "LIBRA_Policy_SameStrong" else {}
        boot_h = cluster_bootstrap_diff(y_te_np, ens_p["LIBRA_Policy_SameStrong"], ens_p[m], hosp_cl, 1000, 2027) if (m != "LIBRA_Policy_SameStrong" and hosp_cl is not None and int(hosp_cl.max()) >= 5) else {}
        ens_rows.append({
            "task": task_name, "method": m,
            "b0_ens_auroc": m0_ens["auroc"], "b0_ens_auprc": m0_ens["auprc"],
            "ens_auroc": me["auroc"], "ens_auprc": me["auprc"], "ens_brier": me["brier"],
            "ens_tp_top15pct_per_1k": me["tp_top15pct_per_1k"], "ens_nb_pt10": me["nb_pt10"],
            "ens_pure_acq_gain_auroc": me["auroc"] - m0_ens["auroc"],
            "ens_pure_acq_gain_auprc": me["auprc"] - m0_ens["auprc"],
            **{f"pat_{k}": v for k, v in boot_p.items()},
            **{f"hosp_{k}": v for k, v in boot_h.items()},
        })

    mech_rows: list[dict] = []
    if need_part_c:
        p1_ens = ens_p["LIBRA_Policy_SameStrong"]
        q1, q2 = np.quantile(p_b0_ens, [1.0 / 3.0, 2.0 / 3.0])
        strata: dict[str, np.ndarray] = {
            "Risk_Low_Tertile": p_b0_ens <= q1,
            "Risk_Mid_Tertile": (p_b0_ens > q1) & (p_b0_ens <= q2),
            "Risk_High_Tertile": p_b0_ens > q2,
            "Window_0_6h": split_ref.test_subgroups["Window_0_6h"],
            "Window_6_24h": split_ref.test_subgroups["Window_6_24h"],
            "Window_24_72h": split_ref.test_subgroups["Window_24_72h"],
            **get_lactate_recency_test_masks(task_name),
        }
        pm_stack = np.stack(libra_b100_pms, axis=0)  # [5, N, P]
        tubes = split_ref.panel_tube_ml
        for st_name, st_mask in strata.items():
            ys = y_te_np[st_mask]
            pm_sub = pm_stack[:, st_mask, :]
            zero_spared = float(100.0 * np.mean(pm_sub.sum(axis=-1) < 0.5))
            mean_ml = float(np.mean((pm_sub * tubes[None, None, :]).sum(axis=-1)))
            sh = pm_sub.mean(axis=(0, 1))
            m0_s = eval_clinical_metrics(p_b0_ens[st_mask], ys)
            m1_s = eval_clinical_metrics(p1_ens[st_mask], ys)
            mech_rows.append({
                "task": task_name, "stratum": st_name, "n_windows": int(st_mask.sum()),
                "event_rate": float(ys.mean()),
                "zero_panel_spared_pct": zero_spared,
                "mean_blood_ml": mean_ml,
                **{f"share_{pn}": float(sh[pi]) for pi, pn in enumerate(split_ref.panel_names)},
                "b0_ens_auroc": m0_s["auroc"], "b1_ens_auroc": m1_s["auroc"],
                "delta_auroc_pp": float(100.0 * (m1_s["auroc"] - m0_s["auroc"])),
                "b0_ens_auprc": m0_s["auprc"], "b1_ens_auprc": m1_s["auprc"],
                "delta_auprc_pp": float(100.0 * (m1_s["auprc"] - m0_s["auprc"])),
            })
        cost_cache.write_text(json.dumps(cost_rows, indent=2), encoding="utf-8")
        mech_cache.write_text(json.dumps(mech_rows, indent=2), encoding="utf-8")

    payload = {"per_seed": per_seed_rows, "ensemble": ens_rows, "max_b0_parity_err": float(max_b0_parity_err)}
    done_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    del split_ref, md_te, pav_te
    gc.collect()
    return {"main": payload, "cost_rows": cost_rows, "mech_rows": mech_rows}


# ------------------------------------------------------------------------------
# Part A Track 2 (`SameFixedMLP`)
# ------------------------------------------------------------------------------
def run_part_a_same_fixed(task_name: str, device: torch.device) -> list[dict]:
    done_path = RUNTIME_107 / f"same_fixed_{task_name}.json"
    if done_path.exists():
        print(f"[Run107] Reusing completed SameFixed ({task_name})", flush=True)
        return json.loads(done_path.read_text(encoding="utf-8"))

    split_ref = load_clinical_task(task_name, dev_seed=0, allow_test=True)
    md_te, pav_te = split_ref.M_test.to(device), split_ref.P_avail_test.to(device)
    y_te_np = split_ref.y_test.cpu().numpy()
    n_te, n_pan = len(y_te_np), len(split_ref.panel_groups)
    rows = []

    print(f"\n=== Part A Track 2 (SameFixedMLP Decoupled): {task_name.upper()} ===", flush=True)
    for seed in SEEDS:
        m_seed = 202700 + 131 * seed
        split = load_clinical_task(task_name, dev_seed=seed, allow_test=True)
        xs_va, xc_va = split.X_val_std.to(device), split.X_val_cdf.to(device)
        md_va, pav_va = split.M_val.to(device), split.P_avail_val.to(device)
        y_va_np = split.y_val.cpu().numpy()
        xs_te, xc_te = split.X_test_std.to(device), split.X_test_cdf.to(device)

        fixed_m = fit_frozen_fixed_mlp(split, seed=m_seed, device=device)
        def pred_fn(xs, xc, mf):
            out = []
            for s in range(0, len(xs), 2048):
                out.append(fixed_m.predict(xs[s:s + 2048], mf[s:s + 2048])[:, 1])
            return torch.cat(out, dim=0).cpu().numpy()

        greedy_sc = compute_greedy_static_panel_order(
            pred_fn, split.X_train_std.to(device), split.X_train_cdf.to(device),
            split.M_train.to(device), split.P_avail_train.to(device), split.y_train.numpy(), split,
        )
        all_groups = (tuple(range(split.num_free)),) + split.panel_groups
        costs_all = np.concatenate([[1.0], split.panel_costs])
        bm_w = BenchmarkSplit(
            name=task_name, metric="auroc", num_con=split.num_total_features, num_cat=0, most_categories=0,
            out_dim=2, groups=all_groups, costs=costs_all, max_budget=n_pan,
            sefa_config_num=7, dime_config_num=4, gdfs_config_num=3, fixed_config_num=7,
            X_train_std=split.X_train_std, X_val_std=split.X_val_std, X_test_std=None,
            X_train_cdf=split.X_train_cdf, X_val_cdf=split.X_val_cdf, X_test_cdf=None,
            y_train=split.y_train, y_val=split.y_val, y_test=None, M_train=split.M_train, M_val=split.M_val, M_test=None,
        )
        aaco_fixed = SamePredictorCounterfactualPolicy(OfficialBaselinePolicy("fixed_mlp", fixed_m, bm_w, use_cdf=False), bm_w, mode="aaco_knn", seed=m_seed)
        libra_pnet, _ = fit_libra_policy_on_frozen_fixed(fixed_m, split, seed=m_seed, device=device)

        rng_va = np.random.default_rng(30700 + seed)
        rng_te = np.random.default_rng(40700 + seed)
        ex_va = {"greedy_scores": greedy_sc, "aaco_fixed": aaco_fixed, "libra_pnet": libra_pnet, "rand_prio": torch.from_numpy(rng_va.random((len(y_va_np), n_pan)).astype(np.float32)).to(device)}
        ex_te = {"greedy_scores": greedy_sc, "aaco_fixed": aaco_fixed, "libra_pnet": libra_pnet, "rand_prio": torch.from_numpy(rng_te.random((n_te, n_pan)).astype(np.float32)).to(device)}

        def make_sfn(ex):
            def _s(m, x_s, x_c, md, pma, pmav, rem, c_ov):
                return _score_same_fixed(m, fixed_m, ex, x_s, x_c, md, pma, pmav, split, rem)
            return _s

        cals = {}
        vc: dict = {}
        for m in SAME_FIXED_METHODS:
            pvr, _, _, _, _, _ = _allocate_same_pred(make_sfn(ex_va), pred_fn, m, xs_va, xc_va, md_va, pav_va, split, 1.00, None, vc)
            cals[m] = PostHocTemperatureCalibrator.fit_on_val(pvr, y_va_np)

        tc: dict = {}
        b0_raw_r = None
        b0_map: dict[str, tuple[float, float]] = {}
        for B in BUDGETS:
            for m in SAME_FIXED_METHODS:
                p_te, p_raw, _, r_c, r_ml, lat = _allocate_same_pred(
                    make_sfn(ex_te), pred_fn, m, xs_te, xc_te, md_te, pav_te, split, B,
                    cals[m], tc if B >= 0.75 else None,
                )
                met = eval_clinical_metrics(p_te, y_te_np)
                if abs(B) < 1e-9:
                    b0_map[m] = (met["auroc"], met["auprc"])
                    if b0_raw_r is None:
                        b0_raw_r = p_raw
                    else:
                        assert float(np.max(np.abs(p_raw - b0_raw_r))) < 1e-12
                a0, p0 = b0_map[m]
                rows.append({
                    "task": task_name, "seed": seed, "budget": B, "method": m,
                    "realized_cost": r_c, "realized_blood_ml": r_ml, "latency_ms": lat, **met,
                    "pure_acq_gain_auroc": met["auroc"] - a0, "pure_acq_gain_auprc": met["auprc"] - p0,
                })
        r_lb = next(r for r in reversed(rows) if r["seed"] == seed and abs(r["budget"] - 1.0) < 1e-9 and r["method"] == "LIBRA_Policy_SameFixed")
        r_rn = next(r for r in reversed(rows) if r["seed"] == seed and abs(r["budget"] - 1.0) < 1e-9 and r["method"] == "Random_SameFixed")
        print(f"  [{task_name:18s} FixedMLP s={seed}] LIBRA={r_lb['auroc']:.4f}/{r_lb['auprc']:.4f} vs Random={r_rn['auroc']:.4f}/{r_rn['auprc']:.4f}", flush=True)
        del split, fixed_m, aaco_fixed, libra_pnet
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    done_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    del split_ref, md_te, pav_te
    gc.collect()
    return rows


# ------------------------------------------------------------------------------
# Part B (`Zero-Shot Cross-System Transfer`)
# ------------------------------------------------------------------------------
def run_part_b_transfer(direction: str, device: torch.device) -> dict:
    done_path = RUNTIME_107 / f"transfer_{direction}.json"
    if done_path.exists():
        print(f"[Run107] Reusing completed Zero-Shot Transfer ({direction})", flush=True)
        return json.loads(done_path.read_text(encoding="utf-8"))

    t_ref = load_harmonized_transfer_task(direction, dev_seed=0, allow_test=True)
    xs_tgt = t_ref.X_tgt_test_std.to(device)
    xc_tgt = t_ref.X_tgt_test_cdf.to(device)
    md_tgt = t_ref.M_tgt_test.to(device)
    pav_tgt = t_ref.P_avail_tgt_test.to(device)
    y_tgt_np = t_ref.y_tgt_test.cpu().numpy()
    pat_cl = t_ref.tgt_cluster_idx
    hosp_cl = t_ref.tgt_hosp_cluster_idx

    rows = []
    ens_b100: dict[str, list[np.ndarray]] = {m: [] for m in TRANSFER_METHODS}
    print(f"\n=== Part B Zero-Shot Cross-System Transfer: {direction.upper()} (Target N={len(y_tgt_np)}) ===", flush=True)

    for seed in SEEDS:
        m_seed = 202800 + 131 * seed
        # Build a source-ONLY ClinicalCohortSplit view (`test=None`) so fit_* sees ZERO target data!
        src_view = ClinicalCohortSplit(
            task_name=direction, cohort_label=t_ref.source_label,
            num_free=t_ref.num_free, num_total_features=t_ref.num_total_features,
            panel_names=t_ref.panel_names, panel_groups=t_ref.panel_groups,
            panel_costs=t_ref.panel_costs, panel_tube_ml=t_ref.panel_tube_ml,
            X_train_std=t_ref.X_src_train_std, X_val_std=t_ref.X_src_val_std, X_test_std=None,
            X_train_cdf=t_ref.X_src_train_cdf, X_val_cdf=t_ref.X_src_val_cdf, X_test_cdf=None,
            M_train=t_ref.M_src_train, M_val=t_ref.M_src_val, M_test=None,
            P_avail_train=t_ref.P_avail_src_train, P_avail_val=t_ref.P_avail_src_val, P_avail_test=None,
            y_train=t_ref.y_src_train, y_val=t_ref.y_src_val, y_test=None,
            test_cluster_idx=None, test_hosp_cluster_idx=None, test_subgroups=None, cohort_summary=t_ref.metadata,
        )
        xs_va, xc_va = src_view.X_val_std.to(device), src_view.X_val_cdf.to(device)
        md_va, pav_va = src_view.M_val.to(device), src_view.P_avail_val.to(device)
        y_va_np = src_view.y_val.cpu().numpy()

        # Fit end-to-end baselines & LIBRA on Source ONLY
        mods_e2e = fit_all_clinical_baselines(src_view, seed=m_seed, device=device)
        libra_e2e = fit_clinical_libra(src_view, seed=m_seed, device=device)

        # Fit Stage-1 frozen strong predictor & decoupled policies on Source ONLY
        strong_p = fit_stage1_strong_predictor(src_view, seed=m_seed, device=device)
        def pfn_s(xs, xc, mf):
            return strong_p.predict_proba(xs, xc, mf)[:, 1].cpu().numpy()

        ex_ss = {
            "aaco_strong": AACOCounterfactualSameStrong(strong_p, src_view, seed=m_seed, max_ref=4096, k_neighbors=20),
            "libra_agent": fit_libra_policy_on_frozen_predictor(strong_p, src_view, seed=m_seed, device=device, deconfound=True),
        }
        def sfn_ss(m, x_s, x_c, md, pma, pmav, rem, c_ov):
            return _score_same_strong(m, strong_p, ex_ss, x_s, x_c, md, pma, pmav, src_view, rem, cost_override=None)

        # Calibrators fitted strictly on Source validation set (ZERO target labels!)
        cals: dict[str, PostHocTemperatureCalibrator] = {}
        vc_e2e, vc_ss = {}, {}
        for m in ("FixedMLP", "SEFA", "DIME", "GDFS", "LIBRA"):
            pvr, _, _, _, _ = allocate_cohort_budget(m, mods_e2e, libra_e2e, xs_va, xc_va, md_va, pav_va, src_view, 1.00, True, None, vc_e2e)
            cals[m] = PostHocTemperatureCalibrator.fit_on_val(pvr, y_va_np)
        for m in ("Routine_BloodGas_SameStrong", "AACO_kNN_SameStrong", "LIBRA_Policy_SameStrong"):
            pvr, _, _, _, _, _ = _allocate_same_pred(sfn_ss, pfn_s, m, xs_va, xc_va, md_va, pav_va, src_view, 1.00, None, vc_ss)
            cals[m] = PostHocTemperatureCalibrator.fit_on_val(pvr, y_va_np)

        # Deploy zero-shot onto Target locked test set
        tc_e2e, tc_ss = {}, {}
        for B in TRANSFER_BUDGETS:
            for m in ("FixedMLP", "SEFA", "DIME", "GDFS", "LIBRA"):
                p_t, _, r_c, r_ml, lat = allocate_cohort_budget(
                    m, mods_e2e, libra_e2e, xs_tgt, xc_tgt, md_tgt, pav_tgt, src_view, B, True, cals[m], tc_e2e if B >= 0.75 else None
                )
                met = eval_clinical_metrics(p_t, y_tgt_np)
                rows.append({"direction": direction, "seed": seed, "budget": B, "method": m, "realized_cost": r_c, "realized_blood_ml": r_ml, "latency_ms": lat, **met})
                if abs(B - 1.00) < 1e-9:
                    ens_b100[m].append(p_t)
            for m in ("Routine_BloodGas_SameStrong", "AACO_kNN_SameStrong", "LIBRA_Policy_SameStrong"):
                p_t, _, _, r_c, r_ml, lat = _allocate_same_pred(
                    sfn_ss, pfn_s, m, xs_tgt, xc_tgt, md_tgt, pav_tgt, src_view, B, cals[m], tc_ss if B >= 0.75 else None
                )
                met = eval_clinical_metrics(p_t, y_tgt_np)
                rows.append({"direction": direction, "seed": seed, "budget": B, "method": m, "realized_cost": r_c, "realized_blood_ml": r_ml, "latency_ms": lat, **met})
                if abs(B - 1.00) < 1e-9:
                    ens_b100[m].append(p_t)

        r_lb = next(r for r in reversed(rows) if r["seed"] == seed and abs(r["budget"] - 1.0) < 1e-9 and r["method"] == "LIBRA")
        r_ls = next(r for r in reversed(rows) if r["seed"] == seed and abs(r["budget"] - 1.0) < 1e-9 and r["method"] == "LIBRA_Policy_SameStrong")
        r_sf = next(r for r in reversed(rows) if r["seed"] == seed and abs(r["budget"] - 1.0) < 1e-9 and r["method"] == "SEFA")
        print(f"  [{direction} s={seed} B=1.00] LIBRA={r_lb['auroc']:.4f}/{r_lb['auprc']:.4f} | LIBRA_Pol={r_ls['auroc']:.4f}/{r_ls['auprc']:.4f} | SEFA={r_sf['auroc']:.4f}/{r_sf['auprc']:.4f}", flush=True)
        del src_view, mods_e2e, libra_e2e, strong_p, ex_ss
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ens_p = {m: np.mean(np.stack(ens_b100[m], axis=0), axis=0) for m in TRANSFER_METHODS}
    ens_rows = []
    for m in TRANSFER_METHODS:
        me = eval_clinical_metrics(ens_p[m], y_tgt_np)
        boot_p = cluster_bootstrap_diff(y_tgt_np, ens_p["LIBRA"], ens_p[m], pat_cl, 1000, 2026) if m != "LIBRA" else {}
        boot_h = cluster_bootstrap_diff(y_tgt_np, ens_p["LIBRA"], ens_p[m], hosp_cl, 1000, 2027) if (m != "LIBRA" and hosp_cl is not None and int(hosp_cl.max()) >= 5) else {}
        ens_rows.append({
            "direction": direction, "method": m,
            "ens_auroc": me["auroc"], "ens_auprc": me["auprc"], "ens_brier": me["brier"],
            "ens_tp_top15pct_per_1k": me["tp_top15pct_per_1k"], "ens_nb_pt10": me["nb_pt10"],
            **{f"pat_{k}": v for k, v in boot_p.items()},
            **{f"hosp_{k}": v for k, v in boot_h.items()},
        })
    payload = {"per_seed": rows, "ensemble": ens_rows}
    done_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    del t_ref, xs_tgt, xc_tgt, md_tgt, pav_tgt
    gc.collect()
    return payload


def export_all_107(ss_res: list[dict], sf_rows: list[dict], tr_res: list[dict]) -> None:
    ss_per_seed = [r for d in ss_res for r in d["main"]["per_seed"]]
    ss_ens = [r for d in ss_res for r in d["main"]["ensemble"]]
    cost_rows = [r for d in ss_res for r in d["cost_rows"]]
    mech_rows = [r for d in ss_res for r in d["mech_rows"]]

    df_ssp = pd.DataFrame(ss_per_seed)
    df_ssp.to_csv(HERE / "SAME_STRONG_PER_SEED.csv", index=False)
    pd.DataFrame(ss_ens).to_csv(HERE / "SAME_STRONG_ENSEMBLE_B100.csv", index=False)

    # Summarize SameStrong
    ss_sum = []
    for (tk, b, m), grp in df_ssp.groupby(["task", "budget", "method"], sort=False):
        lb = df_ssp[(df_ssp["task"] == tk) & (df_ssp["budget"] == b) & (df_ssp["method"] == "LIBRA_Policy_SameStrong")].sort_values("seed")
        gs = grp.sort_values("seed")
        diff_a = lb["auroc"].to_numpy() - gs["auroc"].to_numpy()
        diff_p = lb["auprc"].to_numpy() - gs["auprc"].to_numpy()
        ss_sum.append({
            "task": tk, "budget": float(b), "method": m,
            "auroc_mean": float(gs["auroc"].mean()), "auroc_sd": float(gs["auroc"].std(ddof=1)),
            "auprc_mean": float(gs["auprc"].mean()), "auprc_sd": float(gs["auprc"].std(ddof=1)),
            "brier_mean": float(gs["brier"].mean()),
            "pure_acq_gain_auroc_mean": float(gs["pure_acq_gain_auroc"].mean()),
            "pure_acq_gain_auprc_mean": float(gs["pure_acq_gain_auprc"].mean()),
            "realized_cost_mean": float(gs["realized_cost"].mean()),
            "realized_blood_ml_mean": float(gs["realized_blood_ml"].mean()),
            "latency_ms_mean": float(gs["latency_ms"].mean()),
            "paired_p_auroc_vs_libra_pol": float(stats.ttest_rel(lb["auroc"], gs["auroc"]).pvalue) if m != "LIBRA_Policy_SameStrong" and np.std(diff_a, ddof=1) > 1e-12 else np.nan,
            "paired_p_auprc_vs_libra_pol": float(stats.ttest_rel(lb["auprc"], gs["auprc"]).pvalue) if m != "LIBRA_Policy_SameStrong" and np.std(diff_p, ddof=1) > 1e-12 else np.nan,
        })
    pd.DataFrame(ss_sum).to_csv(HERE / "SAME_STRONG_SUMMARY.csv", index=False)

    df_sf = pd.DataFrame(sf_rows)
    sf_sum = []
    for (tk, b, m), grp in df_sf.groupby(["task", "budget", "method"], sort=False):
        lb = df_sf[(df_sf["task"] == tk) & (df_sf["budget"] == b) & (df_sf["method"] == "LIBRA_Policy_SameFixed")].sort_values("seed")
        gs = grp.sort_values("seed")
        diff_a = lb["auroc"].to_numpy() - gs["auroc"].to_numpy()
        sf_sum.append({
            "task": tk, "budget": float(b), "method": m,
            "auroc_mean": float(gs["auroc"].mean()), "auroc_sd": float(gs["auroc"].std(ddof=1)),
            "auprc_mean": float(gs["auprc"].mean()), "auprc_sd": float(gs["auprc"].std(ddof=1)),
            "brier_mean": float(gs["brier"].mean()),
            "pure_acq_gain_auroc_mean": float(gs["pure_acq_gain_auroc"].mean()),
            "pure_acq_gain_auprc_mean": float(gs["pure_acq_gain_auprc"].mean()),
            "paired_p_auroc_vs_libra_fixed": float(stats.ttest_rel(lb["auroc"], gs["auroc"]).pvalue) if m != "LIBRA_Policy_SameFixed" and np.std(diff_a, ddof=1) > 1e-12 else np.nan,
        })
    pd.DataFrame(sf_sum).to_csv(HERE / "SAME_FIXED_SUMMARY.csv", index=False)

    tr_per_seed = [r for d in tr_res for r in d["per_seed"]]
    tr_ens = [r for d in tr_res for r in d["ensemble"]]
    df_tp = pd.DataFrame(tr_per_seed)
    tr_sum = []
    for (dr, b, m), grp in df_tp.groupby(["direction", "budget", "method"], sort=False):
        gs = grp.sort_values("seed")
        tr_sum.append({
            "direction": dr, "budget": float(b), "method": m,
            "auroc_mean": float(gs["auroc"].mean()), "auroc_sd": float(gs["auroc"].std(ddof=1)),
            "auprc_mean": float(gs["auprc"].mean()), "auprc_sd": float(gs["auprc"].std(ddof=1)),
            "brier_mean": float(gs["brier"].mean()),
            "realized_cost_mean": float(gs["realized_cost"].mean()),
            "realized_blood_ml_mean": float(gs["realized_blood_ml"].mean()),
            "latency_ms_mean": float(gs["latency_ms"].mean()),
        })
    pd.DataFrame(tr_sum).to_csv(HERE / "ZERO_SHOT_TRANSFER_SUMMARY.csv", index=False)
    pd.DataFrame(tr_ens).to_csv(HERE / "ZERO_SHOT_TRANSFER_ENSEMBLE.csv", index=False)

    df_cs = pd.DataFrame(cost_rows)
    cs_sum = df_cs.groupby(["task", "regime", "method"], sort=False)[
        ["auroc", "auprc", "brier", "realized_blood_ml", "share_blood_gas", "share_cbc", "share_chem_renal", "share_coag"]
    ].mean().reset_index()
    cs_sum.to_csv(HERE / "COST_SENSITIVITY_SUMMARY.csv", index=False)
    pd.DataFrame(mech_rows).to_csv(HERE / "ROUTING_MECHANISM.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()

    write_seal107()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    ss_res = [run_part_a_and_c_same_strong(tk, device) for tk in CLINICAL_TASKS]
    sf_rows = [r for tk in TRACK2_TASKS for r in run_part_a_same_fixed(tk, device)]
    tr_res = [run_part_b_transfer(dr, device) for dr in TRANSFER_DIRS]
    export_all_107(ss_res, sf_rows, tr_res)
    print(f"\n[Run107] All decoupling, zero-shot transfer, cost sensitivity & routing interpretability complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
