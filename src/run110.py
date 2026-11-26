"""Experiment 110 Runner: Policy Forensics, On-Policy Bellman Rollout & Zero-Label Transfer Ablation.

Three strict-fairness forensic parts sharing `DualScaleCrossResPredictor`:
  - Part A (`--part A`): Clinical `eicu_multicenter` & `mimic_cvicu` (`seeds 0..4`, `B in {0.0, 0.5, 1.0, 1.5, 2.0}`)
    comparing 4 Stage-2 policies on the EXACT SAME frozen Stage-1 predictor (`b0_parity < 1e-12`).
  - Part B (`--part B`): Zero-Shot Cross-System Transfer (`mimic_to_eicu`, `eicu_to_mimic`) comparing
    all 4 SameStrong policies (`UnlabeledTargetStd`) + paired unit-shift ablation (`NoTargetStd` vs
    `UnlabeledTargetStd` at `B=1.00`) across `FixedMLP`, `SEFA`, `DIME_Policy_SameStrong`,
    `LIBRA_Deconf_SameStrong`, `LIBRA_OnPolicy_Deconf_SameStrong`, and `LIBRA`.
  - Part C (`--part C`): Causal MNAR Policy Forensics on the EXACT SAME frozen Stage-1 `obs_pred` across
    Synthetic EHR (`alpha in {0.0, 2.0, 3.0}`, `seeds 0..4`) & PhysioNet Semi-Synth (`blind seeds 5..9`).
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
import pyarrow as pa
from scipy import stats
import torch

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP100 = ROOT / "experiments" / "100_scope_public_benchmarks"
EXP106 = ROOT / "experiments" / "106_libra_tricohort_nmi"
EXP107 = ROOT / "experiments" / "107_libra_clinical_decoupling_and_transfer"
EXP108 = ROOT / "experiments" / "108_libra_mnar_causal_intervention"

for _p in (str(HERE), str(EXP100), str(EXP106), str(EXP107), str(EXP108)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset106 import ClinicalCohortSplit  # noqa: E402
from forensics110 import (  # noqa: E402
    evaluate_same_strong_mnar_worlds,
    fit_dime_policy_mnar_110,
    fit_libra_on_policy_clinical,
    fit_libra_on_policy_mnar_110,
    load_harmonized_transfer_with_std_ablation,
    safe_load_clinical_task,
)
from mnar_sim108 import (  # noqa: E402
    _fit_predictor_core,
    fit_libra_policy_108,
    make_physionet_semisynth_mnar,
    make_synthetic_mnar_ehr,
)
from models106 import (  # noqa: E402
    PostHocTemperatureCalibrator,
    eval_clinical_metrics,
    fit_all_clinical_baselines,
    fit_clinical_libra,
)
from run106 import allocate_cohort_budget, cluster_bootstrap_diff  # noqa: E402
from run107 import _allocate_same_pred, _score_same_strong  # noqa: E402
from samepred_models107 import (  # noqa: E402
    fit_dime_policy_same_strong,
    fit_libra_policy_on_frozen_predictor,
    fit_stage1_strong_predictor,
)

RUNTIME_110 = Path(str(Path(os.environ.get("LIBRA_OUTPUT_DIR", "outputs")) / "110_libra_policy_forensics_and_transfer_ablation"))
RUNTIME_110.mkdir(parents=True, exist_ok=True)

PART_A_TASKS = ("eicu_multicenter", "mimic_cvicu")
PART_A_SEEDS = (0, 1, 2, 3, 4)
PART_A_BUDGETS = (0.00, 0.50, 1.00, 1.50, 2.00)

FOUR_POLICIES = (
    "DIME_Policy_SameStrong",
    "LIBRA_NoDeconf_SameStrong",
    "LIBRA_Deconf_SameStrong",
    "LIBRA_OnPolicy_Deconf_SameStrong",
)

PART_B_DIRS = ("mimic_to_eicu", "eicu_to_mimic")
PART_B_SEEDS = (0, 1, 2, 3, 4)
PART_B_BUDGETS = (0.00, 0.50, 1.00, 1.50, 2.00)
STD_ABLATION_METHODS = (
    "FixedMLP",
    "SEFA",
    "DIME_Policy_SameStrong",
    "LIBRA_Deconf_SameStrong",
    "LIBRA_OnPolicy_Deconf_SameStrong",
    "LIBRA",
)

PART_C_ALPHAS = (0.0, 2.0, 3.0)
PART_C_SYNTH_SEEDS = (0, 1, 2, 3, 4)
PART_C_PHYSIO_SEEDS = (5, 6, 7, 8, 9)


def write_seal110() -> dict[str, str]:
    files = ("forensics110.py", "run110.py", "verify110.py")
    hashes = {fn: hashlib.sha256((HERE / fn).read_bytes()).hexdigest() for fn in files}
    seal_path = HERE / "SEAL110.json"
    if not seal_path.exists():
        seal_path.write_text(
            json.dumps(
                {
                    "experiment": "110_libra_policy_forensics_and_transfer_ablation",
                    "part_a_tasks": list(PART_A_TASKS),
                    "part_a_seeds": list(PART_A_SEEDS),
                    "part_a_budgets": list(PART_A_BUDGETS),
                    "four_policies": list(FOUR_POLICIES),
                    "part_b_dirs": list(PART_B_DIRS),
                    "part_b_seeds": list(PART_B_SEEDS),
                    "std_ablation_methods": list(STD_ABLATION_METHODS),
                    "part_c_alphas": list(PART_C_ALPHAS),
                    "part_c_synth_seeds": list(PART_C_SYNTH_SEEDS),
                    "part_c_physio_seeds": list(PART_C_PHYSIO_SEEDS),
                    "sha256": hashes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return hashes


def _score_4pol(
    policy_name: str,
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
    if policy_name == "DIME_Policy_SameStrong":
        return _score_same_strong(
            "DIME_Policy_SameStrong", predictor, extras, xs, xc, md, pm_acq, pm_avail, split, rem_steps, cost_override
        )
    elig = (1.0 - pm_acq) * pm_avail
    agent = extras["agents"][policy_name]
    sc = agent.score_panels(xs, xc, md, pm_acq, pm_avail, rem_steps=rem_steps)
    return torch.where(elig > 0.5, sc, torch.full_like(sc, -1e9))


# ==============================================================================
# Part A: Clinical Single-Predictor 4-Policy Forensics (`eicu_multicenter`, `mimic_cvicu`)
# ==============================================================================
def run_part_a_task(task_name: str, device: torch.device) -> dict:
    done_path = RUNTIME_110 / f"part_a_{task_name}.json"
    if done_path.exists():
        print(f"[Run110] Reusing Part A ({task_name})", flush=True)
        return json.loads(done_path.read_text(encoding="utf-8"))

    split_ref = safe_load_clinical_task(task_name, dev_seed=0, allow_test=True)
    md_te = split_ref.M_test.to(device)
    pav_te = split_ref.P_avail_test.to(device)
    y_te_np = split_ref.y_test.cpu().numpy()
    pat_cl = split_ref.test_cluster_idx
    hosp_cl = split_ref.test_hosp_cluster_idx

    per_seed_rows: list[dict] = []
    ens_b100: dict[str, list[np.ndarray]] = {m: [] for m in FOUR_POLICIES}
    max_b0_err = 0.0

    print(f"\n=== Exp 110 Part A (4-Policy SameStrong Forensics): {task_name.upper()} (Test N={len(y_te_np)}) ===", flush=True)
    for seed in PART_A_SEEDS:
        t0 = time.time()
        m_seed = 211000 + 131 * seed
        split = safe_load_clinical_task(task_name, dev_seed=seed, allow_test=True)
        xs_va, xc_va = split.X_val_std.to(device), split.X_val_cdf.to(device)
        md_va, pav_va = split.M_val.to(device), split.P_avail_val.to(device)
        y_va_np = split.y_val.cpu().numpy()
        xs_te, xc_te = split.X_test_std.to(device), split.X_test_cdf.to(device)

        predictor = fit_stage1_strong_predictor(split, seed=m_seed, device=device)

        def pred_fn(xs, xc, mf):
            return predictor.predict_proba(xs, xc, mf)[:, 1].cpu().numpy()

        dime_vnet = fit_dime_policy_same_strong(predictor, split, seed=m_seed, device=device)
        ag_nodec = fit_libra_policy_on_frozen_predictor(predictor, split, seed=m_seed, device=device, deconfound=False)
        ag_dec = fit_libra_policy_on_frozen_predictor(predictor, split, seed=m_seed, device=device, deconfound=True)
        ag_onpol = fit_libra_on_policy_clinical(predictor, split, seed=m_seed, device=device)

        extras = {
            "dime_vnet": dime_vnet,
            "agents": {
                "LIBRA_NoDeconf_SameStrong": ag_nodec,
                "LIBRA_Deconf_SameStrong": ag_dec,
                "LIBRA_OnPolicy_Deconf_SameStrong": ag_onpol,
            },
        }

        def sfn(m, x_s, x_c, md, pma, pmav, rem, c_ov):
            return _score_4pol(m, predictor, extras, x_s, x_c, md, pma, pmav, split, rem, c_ov)

        cals: dict[str, PostHocTemperatureCalibrator] = {}
        vc: dict = {}
        for m in FOUR_POLICIES:
            p_vr, _, _, _, _, _ = _allocate_same_pred(sfn, pred_fn, m, xs_va, xc_va, md_va, pav_va, split, 1.00, None, vc)
            cals[m] = PostHocTemperatureCalibrator.fit_on_val(p_vr, y_va_np)

        tc: dict = {}
        b0_raw_ref = None
        b0_auc_ref = None
        b0_prc_ref = None
        b0_by_m: dict[str, tuple[float, float]] = {}

        for B in PART_A_BUDGETS:
            for m in FOUR_POLICIES:
                p_te, p_raw, _, r_c, r_ml, lat = _allocate_same_pred(
                    sfn, pred_fn, m, xs_te, xc_te, md_te, pav_te, split, B,
                    calibrator=cals[m], stage0_cache=tc if B >= 0.75 else None,
                )
                met = eval_clinical_metrics(p_te, y_te_np)
                if abs(B) < 1e-9:
                    b0_by_m[m] = (met["auroc"], met["auprc"])
                    if b0_raw_ref is None:
                        b0_raw_ref, b0_auc_ref, b0_prc_ref = p_raw, met["auroc"], met["auprc"]
                    else:
                        d_raw = float(np.max(np.abs(p_raw - b0_raw_ref)))
                        d_auc = abs(met["auroc"] - float(b0_auc_ref))
                        d_prc = abs(met["auprc"] - float(b0_prc_ref))
                        max_b0_err = max(max_b0_err, d_raw, d_auc, d_prc)
                        assert max(d_raw, d_auc, d_prc) < 1e-12, f"B=0 parity err {m}: {d_raw}, {d_auc}, {d_prc}"
                a0, p0 = b0_by_m[m]
                per_seed_rows.append({
                    "task": task_name,
                    "seed": seed,
                    "budget": float(B),
                    "method": m,
                    "realized_cost": float(r_c),
                    "realized_blood_ml": float(r_ml),
                    "latency_ms": float(lat),
                    **met,
                    "pure_acq_gain_auroc": float(met["auroc"] - a0),
                    "pure_acq_gain_auprc": float(met["auprc"] - p0),
                    "b0_parity_err": float(max_b0_err) if abs(B) < 1e-9 else 0.0,
                })
                if abs(B - 1.00) < 1e-9:
                    ens_b100[m].append(p_te)

        row_map = {r["method"]: r for r in per_seed_rows if r["seed"] == seed and abs(r["budget"] - 1.00) < 1e-9}
        print(
            f"  [{task_name:16s} s={seed} B=1.00] "
            f"DIME={row_map['DIME_Policy_SameStrong']['auroc']:.4f} | "
            f"NoDec={row_map['LIBRA_NoDeconf_SameStrong']['auroc']:.4f} | "
            f"Dec={row_map['LIBRA_Deconf_SameStrong']['auroc']:.4f} | "
            f"OnPol={row_map['LIBRA_OnPolicy_Deconf_SameStrong']['auroc']:.4f} [{time.time()-t0:.1f}s]",
            flush=True,
        )
        del split, predictor, dime_vnet, ag_nodec, ag_dec, ag_onpol, extras
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ens_p = {m: np.mean(np.stack(ens_b100[m], axis=0), axis=0) for m in FOUR_POLICIES}
    ens_rows: list[dict] = []
    for m in FOUR_POLICIES:
        me = eval_clinical_metrics(ens_p[m], y_te_np)
        boot_vs_dec_p = cluster_bootstrap_diff(y_te_np, ens_p["LIBRA_Deconf_SameStrong"], ens_p[m], pat_cl, 1000, 2110) if m != "LIBRA_Deconf_SameStrong" else {}
        boot_vs_onpol_p = cluster_bootstrap_diff(y_te_np, ens_p["LIBRA_OnPolicy_Deconf_SameStrong"], ens_p[m], pat_cl, 1000, 2111) if m != "LIBRA_OnPolicy_Deconf_SameStrong" else {}
        boot_vs_dec_h = cluster_bootstrap_diff(y_te_np, ens_p["LIBRA_Deconf_SameStrong"], ens_p[m], hosp_cl, 1000, 2112) if (m != "LIBRA_Deconf_SameStrong" and hosp_cl is not None and int(hosp_cl.max()) >= 5) else {}
        boot_vs_onpol_h = cluster_bootstrap_diff(y_te_np, ens_p["LIBRA_OnPolicy_Deconf_SameStrong"], ens_p[m], hosp_cl, 1000, 2113) if (m != "LIBRA_OnPolicy_Deconf_SameStrong" and hosp_cl is not None and int(hosp_cl.max()) >= 5) else {}
        ens_rows.append({
            "task": task_name,
            "method": m,
            **{f"ens_{k}": v for k, v in me.items()},
            **{f"vs_deconf_pat_{k}": v for k, v in boot_vs_dec_p.items()},
            **{f"vs_onpol_pat_{k}": v for k, v in boot_vs_onpol_p.items()},
            **{f"vs_deconf_hosp_{k}": v for k, v in boot_vs_dec_h.items()},
            **{f"vs_onpol_hosp_{k}": v for k, v in boot_vs_onpol_h.items()},
        })

    payload = {"per_seed": per_seed_rows, "ensemble": ens_rows, "max_b0_parity_err": float(max_b0_err)}
    done_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    del split_ref, md_te, pav_te
    gc.collect()
    return payload


# ==============================================================================
# Part B: Zero-Shot Transfer Forensics + Target Standardization Unit-Shift Ablation
# ==============================================================================
def run_part_b_dir(direction: str, device: torch.device) -> dict:
    done_path = RUNTIME_110 / f"part_b_{direction}.json"
    if done_path.exists():
        print(f"[Run110] Reusing Part B ({direction})", flush=True)
        return json.loads(done_path.read_text(encoding="utf-8"))

    t_ref, xs_raw_cpu, xc_raw_cpu = load_harmonized_transfer_with_std_ablation(direction, dev_seed=0, allow_test=True)
    xs_unlab = t_ref.X_tgt_test_std.to(device)
    xc_unlab = t_ref.X_tgt_test_cdf.to(device)
    xs_notgt = xs_raw_cpu.to(device)
    xc_notgt = xc_raw_cpu.to(device)
    md_tgt = t_ref.M_tgt_test.to(device)
    pav_tgt = t_ref.P_avail_tgt_test.to(device)
    y_tgt_np = t_ref.y_tgt_test.cpu().numpy()
    pat_cl = t_ref.tgt_cluster_idx
    hosp_cl = t_ref.tgt_hosp_cluster_idx

    per_seed_rows: list[dict] = []
    std_ablation_rows: list[dict] = []
    ens_b100: dict[str, list[np.ndarray]] = {m: [] for m in FOUR_POLICIES}
    max_b0_err = 0.0

    print(f"\n=== Exp 110 Part B (Cross-System Transfer Forensics & Std Ablation): {direction.upper()} (Target N={len(y_tgt_np)}) ===", flush=True)
    for seed in PART_B_SEEDS:
        t0 = time.time()
        m_seed = 212000 + 131 * seed
        src_view = ClinicalCohortSplit(
            task_name=direction,
            cohort_label=t_ref.source_label,
            num_free=t_ref.num_free,
            num_total_features=t_ref.num_total_features,
            panel_names=t_ref.panel_names,
            panel_groups=t_ref.panel_groups,
            panel_costs=t_ref.panel_costs,
            panel_tube_ml=t_ref.panel_tube_ml,
            X_train_std=t_ref.X_src_train_std,
            X_val_std=t_ref.X_src_val_std,
            X_test_std=None,
            X_train_cdf=t_ref.X_src_train_cdf,
            X_val_cdf=t_ref.X_src_val_cdf,
            X_test_cdf=None,
            M_train=t_ref.M_src_train,
            M_val=t_ref.M_src_val,
            M_test=None,
            P_avail_train=t_ref.P_avail_src_train,
            P_avail_val=t_ref.P_avail_src_val,
            P_avail_test=None,
            y_train=t_ref.y_src_train,
            y_val=t_ref.y_src_val,
            y_test=None,
            test_cluster_idx=None,
            test_hosp_cluster_idx=None,
            test_subgroups=None,
            cohort_summary=t_ref.metadata,
        )
        xs_va, xc_va = src_view.X_val_std.to(device), src_view.X_val_cdf.to(device)
        md_va, pav_va = src_view.M_val.to(device), src_view.P_avail_val.to(device)
        y_va_np = src_view.y_val.cpu().numpy()

        # Fit strictly on Source
        mods_e2e = fit_all_clinical_baselines(src_view, seed=m_seed, device=device)
        libra_e2e = fit_clinical_libra(src_view, seed=m_seed, device=device)
        predictor = fit_stage1_strong_predictor(src_view, seed=m_seed, device=device)

        def pred_fn(xs, xc, mf):
            return predictor.predict_proba(xs, xc, mf)[:, 1].cpu().numpy()

        dime_vnet = fit_dime_policy_same_strong(predictor, src_view, seed=m_seed, device=device)
        ag_nodec = fit_libra_policy_on_frozen_predictor(predictor, src_view, seed=m_seed, device=device, deconfound=False)
        ag_dec = fit_libra_policy_on_frozen_predictor(predictor, src_view, seed=m_seed, device=device, deconfound=True)
        ag_onpol = fit_libra_on_policy_clinical(predictor, src_view, seed=m_seed, device=device)

        extras = {
            "dime_vnet": dime_vnet,
            "agents": {
                "LIBRA_NoDeconf_SameStrong": ag_nodec,
                "LIBRA_Deconf_SameStrong": ag_dec,
                "LIBRA_OnPolicy_Deconf_SameStrong": ag_onpol,
            },
        }

        def sfn(m, x_s, x_c, md, pma, pmav, rem, c_ov):
            return _score_4pol(m, predictor, extras, x_s, x_c, md, pma, pmav, src_view, rem, c_ov)

        # Calibrate strictly on Source val (ZERO target labels)
        cals: dict[str, PostHocTemperatureCalibrator] = {}
        vc_ss, vc_e2e = {}, {}
        for m in FOUR_POLICIES:
            pvr, _, _, _, _, _ = _allocate_same_pred(sfn, pred_fn, m, xs_va, xc_va, md_va, pav_va, src_view, 1.00, None, vc_ss)
            cals[m] = PostHocTemperatureCalibrator.fit_on_val(pvr, y_va_np)
        for m in ("FixedMLP", "SEFA", "LIBRA"):
            pvr, _, _, _, _ = allocate_cohort_budget(m, mods_e2e, libra_e2e, xs_va, xc_va, md_va, pav_va, src_view, 1.00, True, None, vc_e2e)
            cals[m] = PostHocTemperatureCalibrator.fit_on_val(pvr, y_va_np)

        # Evaluate 4 policies across budgets under UnlabeledTargetStd
        tc_unlab: dict = {}
        b0_raw_ref = None
        b0_auc_ref = None
        b0_prc_ref = None
        b0_by_m: dict[str, tuple[float, float]] = {}

        for B in PART_B_BUDGETS:
            for m in FOUR_POLICIES:
                p_t, p_raw, _, r_c, r_ml, lat = _allocate_same_pred(
                    sfn, pred_fn, m, xs_unlab, xc_unlab, md_tgt, pav_tgt, src_view, B,
                    calibrator=cals[m], stage0_cache=tc_unlab if B >= 0.75 else None,
                )
                met = eval_clinical_metrics(p_t, y_tgt_np)
                if abs(B) < 1e-9:
                    b0_by_m[m] = (met["auroc"], met["auprc"])
                    if b0_raw_ref is None:
                        b0_raw_ref, b0_auc_ref, b0_prc_ref = p_raw, met["auroc"], met["auprc"]
                    else:
                        d_raw = float(np.max(np.abs(p_raw - b0_raw_ref)))
                        d_auc = abs(met["auroc"] - float(b0_auc_ref))
                        d_prc = abs(met["auprc"] - float(b0_prc_ref))
                        max_b0_err = max(max_b0_err, d_raw, d_auc, d_prc)
                        assert max(d_raw, d_auc, d_prc) < 1e-12
                a0, p0 = b0_by_m[m]
                per_seed_rows.append({
                    "direction": direction,
                    "seed": seed,
                    "budget": float(B),
                    "method": m,
                    "std_regime": "UnlabeledTargetStd",
                    "realized_cost": float(r_c),
                    "realized_blood_ml": float(r_ml),
                    "latency_ms": float(lat),
                    **met,
                    "pure_acq_gain_auroc": float(met["auroc"] - a0),
                    "pure_acq_gain_auprc": float(met["auprc"] - p0),
                })
                if abs(B - 1.00) < 1e-9:
                    ens_b100[m].append(p_t)
                    std_ablation_rows.append({
                        "direction": direction,
                        "seed": seed,
                        "budget": 1.00,
                        "method": m,
                        "std_regime": "UnlabeledTargetStd",
                        "realized_cost": float(r_c),
                        "realized_blood_ml": float(r_ml),
                        **met,
                    })

        # Evaluate E2E methods at B=1.00 under UnlabeledTargetStd, and ALL 6 ablation methods at B=1.00 under NoTargetStd
        tc_e2e_unlab: dict = {}
        for m in ("FixedMLP", "SEFA", "LIBRA"):
            p_u, _, rc_u, rml_u, _ = allocate_cohort_budget(m, mods_e2e, libra_e2e, xs_unlab, xc_unlab, md_tgt, pav_tgt, src_view, 1.00, True, cals[m], tc_e2e_unlab)
            if m in STD_ABLATION_METHODS:
                std_ablation_rows.append({
                    "direction": direction, "seed": seed, "budget": 1.00, "method": m,
                    "std_regime": "UnlabeledTargetStd", "realized_cost": float(rc_u), "realized_blood_ml": float(rml_u),
                    **eval_clinical_metrics(p_u, y_tgt_np),
                })

        tc_ss_raw, tc_e2e_raw = {}, {}
        for m in ("DIME_Policy_SameStrong", "LIBRA_Deconf_SameStrong", "LIBRA_OnPolicy_Deconf_SameStrong"):
            p_r, _, _, rc_r, rml_r, _ = _allocate_same_pred(sfn, pred_fn, m, xs_notgt, xc_notgt, md_tgt, pav_tgt, src_view, 1.00, cals[m], tc_ss_raw)
            std_ablation_rows.append({
                "direction": direction, "seed": seed, "budget": 1.00, "method": m,
                "std_regime": "NoTargetStd", "realized_cost": float(rc_r), "realized_blood_ml": float(rml_r),
                **eval_clinical_metrics(p_r, y_tgt_np),
            })
        for m in ("FixedMLP", "SEFA", "LIBRA"):
            p_r, _, rc_r, rml_r, _ = allocate_cohort_budget(m, mods_e2e, libra_e2e, xs_notgt, xc_notgt, md_tgt, pav_tgt, src_view, 1.00, True, cals[m], tc_e2e_raw)
            std_ablation_rows.append({
                "direction": direction, "seed": seed, "budget": 1.00, "method": m,
                "std_regime": "NoTargetStd", "realized_cost": float(rc_r), "realized_blood_ml": float(rml_r),
                **eval_clinical_metrics(p_r, y_tgt_np),
            })

        # Print quick seed snapshot
        u_map = {r["method"]: r for r in std_ablation_rows if r["seed"] == seed and r["std_regime"] == "UnlabeledTargetStd"}
        r_map = {r["method"]: r for r in std_ablation_rows if r["seed"] == seed and r["std_regime"] == "NoTargetStd"}
        print(
            f"  [{direction} s={seed} B=1.00] UnlabStd(DIME={u_map['DIME_Policy_SameStrong']['auroc']:.4f}, "
            f"Dec={u_map['LIBRA_Deconf_SameStrong']['auroc']:.4f}, OnPol={u_map['LIBRA_OnPolicy_Deconf_SameStrong']['auroc']:.4f}, "
            f"LIBRA={u_map['LIBRA']['auroc']:.4f}) | NoTgtStd(Dec={r_map['LIBRA_Deconf_SameStrong']['auroc']:.4f}, "
            f"LIBRA={r_map['LIBRA']['auroc']:.4f}) [{time.time()-t0:.1f}s]",
            flush=True,
        )
        del src_view, mods_e2e, libra_e2e, predictor, dime_vnet, ag_nodec, ag_dec, ag_onpol, extras
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ens_p = {m: np.mean(np.stack(ens_b100[m], axis=0), axis=0) for m in FOUR_POLICIES}
    ens_rows = []
    for m in FOUR_POLICIES:
        me = eval_clinical_metrics(ens_p[m], y_tgt_np)
        boot_dec_p = cluster_bootstrap_diff(y_tgt_np, ens_p["LIBRA_Deconf_SameStrong"], ens_p[m], pat_cl, 1000, 2120) if m != "LIBRA_Deconf_SameStrong" else {}
        boot_onp_p = cluster_bootstrap_diff(y_tgt_np, ens_p["LIBRA_OnPolicy_Deconf_SameStrong"], ens_p[m], pat_cl, 1000, 2121) if m != "LIBRA_OnPolicy_Deconf_SameStrong" else {}
        boot_dec_h = cluster_bootstrap_diff(y_tgt_np, ens_p["LIBRA_Deconf_SameStrong"], ens_p[m], hosp_cl, 1000, 2122) if (m != "LIBRA_Deconf_SameStrong" and hosp_cl is not None and int(hosp_cl.max()) >= 5) else {}
        boot_onp_h = cluster_bootstrap_diff(y_tgt_np, ens_p["LIBRA_OnPolicy_Deconf_SameStrong"], ens_p[m], hosp_cl, 1000, 2123) if (m != "LIBRA_OnPolicy_Deconf_SameStrong" and hosp_cl is not None and int(hosp_cl.max()) >= 5) else {}
        ens_rows.append({
            "direction": direction, "method": m,
            **{f"ens_{k}": v for k, v in me.items()},
            **{f"vs_deconf_pat_{k}": v for k, v in boot_dec_p.items()},
            **{f"vs_onpol_pat_{k}": v for k, v in boot_onp_p.items()},
            **{f"vs_deconf_hosp_{k}": v for k, v in boot_dec_h.items()},
            **{f"vs_onpol_hosp_{k}": v for k, v in boot_onp_h.items()},
        })

    payload = {
        "per_seed": per_seed_rows,
        "std_ablation": std_ablation_rows,
        "ensemble": ens_rows,
        "max_b0_parity_err": float(max_b0_err),
    }
    done_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    del t_ref, xs_unlab, xc_unlab, xs_notgt, xc_notgt, md_tgt, pav_tgt
    gc.collect()
    return payload


# ==============================================================================
# Part C: Causal MNAR Policy Forensics on Exact Same Frozen Stage-1 `obs_pred`
# ==============================================================================
def _run_mnar_unit(tag: str, bm, seed_offset: int, device: torch.device) -> list[dict]:
    cache_path = RUNTIME_110 / f"part_c_{tag}.json"
    if cache_path.exists():
        print(f"[Run110] Reusing Part C unit ({tag})", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    t0 = time.time()
    m_seed = seed_offset + 131 * bm.seed
    clean_ref = _fit_predictor_core(
        bm.X_clean_train_std.to(device), bm.X_clean_train_cdf.to(device), bm.M_clean_train.to(device), bm.y_train.to(device),
        bm.X_clean_val_std.to(device), bm.X_clean_val_cdf.to(device), bm.M_clean_val.to(device), bm.y_val.to(device),
        bm, seed=m_seed + 999, device=device,
    )
    obs_pred = _fit_predictor_core(
        bm.X_train_std.to(device), bm.X_train_cdf.to(device), bm.M_train_obs.to(device), bm.y_train.to(device),
        bm.X_val_std.to(device), bm.X_val_cdf.to(device), bm.M_val_obs.to(device), bm.y_val.to(device),
        bm, seed=m_seed, device=device,
    )

    agents = {
        "DIME_Policy_SameStrong": fit_dime_policy_mnar_110(obs_pred, bm, seed=m_seed, device=device),
        "LIBRA_NoDeconf_SameStrong": fit_libra_policy_108(obs_pred, bm, seed=m_seed, device=device, deconfound=False),
        "LIBRA_Deconf_SameStrong": fit_libra_policy_108(obs_pred, bm, seed=m_seed, device=device, deconfound=True),
        "LIBRA_OnPolicy_Deconf_SameStrong": fit_libra_on_policy_mnar_110(obs_pred, bm, seed=m_seed, device=device),
    }

    rows = []
    for m in FOUR_POLICIES:
        met = evaluate_same_strong_mnar_worlds(m, agents[m], clean_ref, bm, device)
        rows.append({"benchmark": bm.name, "alpha": float(bm.alpha), "seed": int(bm.seed), "method": m, **met})

    # Verify exact B=0 Stage-1 predictor parity across all 4 policies
    k0_a = [r["worldA_obs_auroc_k0"] for r in rows]
    k0_b = [r["worldB_do_own_auroc_k0"] for r in rows]
    assert max(k0_a) - min(k0_a) < 1e-12 and max(k0_b) - min(k0_b) < 1e-12

    cache_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    rm = {r["method"]: r for r in rows}
    print(
        f"  [{tag:28s}] WorldB do_k_final: DIME={rm['DIME_Policy_SameStrong']['worldB_do_clean_auroc_k_final']:.4f} | "
        f"NoDec={rm['LIBRA_NoDeconf_SameStrong']['worldB_do_clean_auroc_k_final']:.4f} | "
        f"Dec={rm['LIBRA_Deconf_SameStrong']['worldB_do_clean_auroc_k_final']:.4f} | "
        f"OnPol={rm['LIBRA_OnPolicy_Deconf_SameStrong']['worldB_do_clean_auroc_k_final']:.4f} [{time.time()-t0:.1f}s]",
        flush=True,
    )
    del clean_ref, obs_pred, agents
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def run_part_c_stage(stage_tag: str, device: torch.device) -> list[dict]:
    out: list[dict] = []
    if stage_tag == "physionet":
        for sd in PART_C_PHYSIO_SEEDS:
            bm = make_physionet_semisynth_mnar(seed=sd, allow_test=True)
            out.extend(_run_mnar_unit(f"physio_s{sd}", bm, seed_offset=31000, device=device))
    elif stage_tag.startswith("synth_alpha"):
        alpha = float(stage_tag.replace("synth_alpha", ""))
        for sd in PART_C_SYNTH_SEEDS:
            bm = make_synthetic_mnar_ehr(alpha=alpha, seed=sd, allow_test=True)
            out.extend(_run_mnar_unit(f"synth_a{alpha:.1f}_s{sd}", bm, seed_offset=29000 + int(alpha * 100), device=device))
    else:
        raise ValueError(f"Unknown Part C stage {stage_tag!r}")
    return out


# ==============================================================================
# Export Summaries
# ==============================================================================
def _paired_stats(df: pd.DataFrame, group_cols: list[str], metric: str, ref_method: str, cmp_col: str = "method") -> dict:
    # Helper builds summary inside explicit loops below
    return {}


def export_all_110() -> None:
    # --- Part A ---
    a_files = [RUNTIME_110 / f"part_a_{tk}.json" for tk in PART_A_TASKS]
    if all(p.exists() for p in a_files):
        a_res = [json.loads(p.read_text(encoding="utf-8")) for p in a_files]
        df_ap = pd.DataFrame([r for d in a_res for r in d["per_seed"]])
        df_ap.to_csv(HERE / "PART_A_POLICY_FORENSICS_PER_SEED.csv", index=False)
        pd.DataFrame([r for d in a_res for r in d["ensemble"]]).to_csv(HERE / "PART_A_POLICY_FORENSICS_ENSEMBLE.csv", index=False)

        a_sum = []
        for (tk, b, m), grp in df_ap.groupby(["task", "budget", "method"], sort=False):
            gs = grp.sort_values("seed")
            dec = df_ap[(df_ap["task"] == tk) & (df_ap["budget"] == b) & (df_ap["method"] == "LIBRA_Deconf_SameStrong")].sort_values("seed")
            onp = df_ap[(df_ap["task"] == tk) & (df_ap["budget"] == b) & (df_ap["method"] == "LIBRA_OnPolicy_Deconf_SameStrong")].sort_values("seed")
            da = onp["auroc"].to_numpy() - gs["auroc"].to_numpy()
            da_d = dec["auroc"].to_numpy() - gs["auroc"].to_numpy()
            dp_d = dec["auprc"].to_numpy() - gs["auprc"].to_numpy()
            a_sum.append({
                "task": tk, "budget": float(b), "method": m,
                "auroc_mean": float(gs["auroc"].mean()), "auroc_sd": float(gs["auroc"].std(ddof=1)),
                "auprc_mean": float(gs["auprc"].mean()), "auprc_sd": float(gs["auprc"].std(ddof=1)),
                "brier_mean": float(gs["brier"].mean()),
                "pure_acq_gain_auroc_mean": float(gs["pure_acq_gain_auroc"].mean()),
                "pure_acq_gain_auprc_mean": float(gs["pure_acq_gain_auprc"].mean()),
                "realized_cost_mean": float(gs["realized_cost"].mean()),
                "realized_blood_ml_mean": float(gs["realized_blood_ml"].mean()),
                "paired_p_auroc_vs_deconf": float(stats.ttest_rel(dec["auroc"], gs["auroc"]).pvalue) if m != "LIBRA_Deconf_SameStrong" and np.std(da_d, ddof=1) > 1e-12 else np.nan,
                "paired_p_auprc_vs_deconf": float(stats.ttest_rel(dec["auprc"], gs["auprc"]).pvalue) if m != "LIBRA_Deconf_SameStrong" and np.std(dp_d, ddof=1) > 1e-12 else np.nan,
                "paired_p_auroc_vs_onpolicy": float(stats.ttest_rel(onp["auroc"], gs["auroc"]).pvalue) if m != "LIBRA_OnPolicy_Deconf_SameStrong" and np.std(da, ddof=1) > 1e-12 else np.nan,
            })
        pd.DataFrame(a_sum).to_csv(HERE / "PART_A_POLICY_FORENSICS_SUMMARY.csv", index=False)

    # --- Part B ---
    b_files = [RUNTIME_110 / f"part_b_{d}.json" for d in PART_B_DIRS]
    if all(p.exists() for p in b_files):
        b_res = [json.loads(p.read_text(encoding="utf-8")) for p in b_files]
        df_bp = pd.DataFrame([r for d in b_res for r in d["per_seed"]])
        df_bsa = pd.DataFrame([r for d in b_res for r in d["std_ablation"]])
        df_bp.to_csv(HERE / "PART_B_TRANSFER_PER_SEED.csv", index=False)
        df_bsa.to_csv(HERE / "PART_B_TRANSFER_STD_ABLATION_PER_SEED.csv", index=False)
        pd.DataFrame([r for d in b_res for r in d["ensemble"]]).to_csv(HERE / "PART_B_TRANSFER_ENSEMBLE.csv", index=False)

        b_sum = []
        for (dr, b, m), grp in df_bp.groupby(["direction", "budget", "method"], sort=False):
            gs = grp.sort_values("seed")
            dec = df_bp[(df_bp["direction"] == dr) & (df_bp["budget"] == b) & (df_bp["method"] == "LIBRA_Deconf_SameStrong")].sort_values("seed")
            onp = df_bp[(df_bp["direction"] == dr) & (df_bp["budget"] == b) & (df_bp["method"] == "LIBRA_OnPolicy_Deconf_SameStrong")].sort_values("seed")
            da_d = dec["auroc"].to_numpy() - gs["auroc"].to_numpy()
            da_o = onp["auroc"].to_numpy() - gs["auroc"].to_numpy()
            b_sum.append({
                "direction": dr, "budget": float(b), "method": m,
                "auroc_mean": float(gs["auroc"].mean()), "auroc_sd": float(gs["auroc"].std(ddof=1)),
                "auprc_mean": float(gs["auprc"].mean()), "auprc_sd": float(gs["auprc"].std(ddof=1)),
                "brier_mean": float(gs["brier"].mean()),
                "pure_acq_gain_auroc_mean": float(gs["pure_acq_gain_auroc"].mean()),
                "realized_cost_mean": float(gs["realized_cost"].mean()),
                "realized_blood_ml_mean": float(gs["realized_blood_ml"].mean()),
                "paired_p_auroc_vs_deconf": float(stats.ttest_rel(dec["auroc"], gs["auroc"]).pvalue) if m != "LIBRA_Deconf_SameStrong" and np.std(da_d, ddof=1) > 1e-12 else np.nan,
                "paired_p_auroc_vs_onpolicy": float(stats.ttest_rel(onp["auroc"], gs["auroc"]).pvalue) if m != "LIBRA_OnPolicy_Deconf_SameStrong" and np.std(da_o, ddof=1) > 1e-12 else np.nan,
            })
        pd.DataFrame(b_sum).to_csv(HERE / "PART_B_TRANSFER_POLICIES_SUMMARY.csv", index=False)

        std_sum = []
        for (dr, m), _grp in df_bsa.groupby(["direction", "method"], sort=False):
            un = df_bsa[(df_bsa["direction"] == dr) & (df_bsa["method"] == m) & (df_bsa["std_regime"] == "UnlabeledTargetStd")].sort_values("seed")
            no = df_bsa[(df_bsa["direction"] == dr) & (df_bsa["method"] == m) & (df_bsa["std_regime"] == "NoTargetStd")].sort_values("seed")
            if len(un) == 0 or len(no) == 0:
                continue
            du = un["auroc"].to_numpy() - no["auroc"].to_numpy()
            dp = un["auprc"].to_numpy() - no["auprc"].to_numpy()
            std_sum.append({
                "direction": dr, "method": m,
                "no_tgt_std_auroc_mean": float(no["auroc"].mean()),
                "unlabeled_tgt_std_auroc_mean": float(un["auroc"].mean()),
                "delta_auroc_unlab_minus_raw": float(du.mean()),
                "paired_p_std_auroc": float(stats.ttest_rel(un["auroc"], no["auroc"]).pvalue) if np.std(du, ddof=1) > 1e-12 else np.nan,
                "no_tgt_std_auprc_mean": float(no["auprc"].mean()),
                "unlabeled_tgt_std_auprc_mean": float(un["auprc"].mean()),
                "delta_auprc_unlab_minus_raw": float(dp.mean()),
                "no_tgt_std_brier_mean": float(no["brier"].mean()),
                "unlabeled_tgt_std_brier_mean": float(un["brier"].mean()),
            })
        pd.DataFrame(std_sum).to_csv(HERE / "PART_B_TRANSFER_STD_ABLATION_SUMMARY.csv", index=False)

    # --- Part C ---
    c_files = [RUNTIME_110 / f"part_c_synth_a{a:.1f}_s{s}.json" for a in PART_C_ALPHAS for s in PART_C_SYNTH_SEEDS] + [
        RUNTIME_110 / f"part_c_physio_s{s}.json" for s in PART_C_PHYSIO_SEEDS
    ]
    if all(p.exists() for p in c_files):
        c_rows = [r for p in c_files for r in json.loads(p.read_text(encoding="utf-8"))]
        df_cp = pd.DataFrame(c_rows)
        df_cp.to_csv(HERE / "PART_C_MNAR_FORENSICS_PER_SEED.csv", index=False)

        c_sum = []
        for (bm_name, alpha, m), grp in df_cp.groupby(["benchmark", "alpha", "method"], sort=False):
            gs = grp.sort_values("seed")
            dec = df_cp[(df_cp["benchmark"] == bm_name) & (df_cp["alpha"] == alpha) & (df_cp["method"] == "LIBRA_Deconf_SameStrong")].sort_values("seed")
            onp = df_cp[(df_cp["benchmark"] == bm_name) & (df_cp["alpha"] == alpha) & (df_cp["method"] == "LIBRA_OnPolicy_Deconf_SameStrong")].sort_values("seed")
            da_d = dec["worldB_do_clean_auroc_k_final"].to_numpy() - gs["worldB_do_clean_auroc_k_final"].to_numpy()
            da_o = onp["worldB_do_clean_auroc_k_final"].to_numpy() - gs["worldB_do_clean_auroc_k_final"].to_numpy()
            c_sum.append({
                "benchmark": bm_name, "alpha": float(alpha), "method": m,
                "worldA_obs_seq_auc_mean": float(gs["worldA_obs_seq_auc"].mean()),
                "worldA_obs_k_final_mean": float(gs["worldA_obs_auroc_k_final"].mean()),
                "worldB_do_seq_auc_mean": float(gs["worldB_do_clean_seq_auc"].mean()),
                "worldB_do_k_final_mean": float(gs["worldB_do_clean_auroc_k_final"].mean()),
                "worldB_do_k_final_sd": float(gs["worldB_do_clean_auroc_k_final"].std(ddof=1)),
                "worldB_do_q50_mean": float(gs["worldB_do_clean_q50_auroc"].mean()),
                "worldB_do_diag_k1_pct": float(gs["worldB_do_clean_diag_rate_k1_pct"].mean()),
                "worldB_do_spur_all_pct": float(gs["worldB_do_clean_spur_rate_all_pct"].mean()),
                "paired_p_worldB_kfinal_vs_deconf": float(stats.ttest_rel(dec["worldB_do_clean_auroc_k_final"], gs["worldB_do_clean_auroc_k_final"]).pvalue) if m != "LIBRA_Deconf_SameStrong" and np.std(da_d, ddof=1) > 1e-12 else np.nan,
                "paired_p_worldB_kfinal_vs_onpolicy": float(stats.ttest_rel(onp["worldB_do_clean_auroc_k_final"], gs["worldB_do_clean_auroc_k_final"]).pvalue) if m != "LIBRA_OnPolicy_Deconf_SameStrong" and np.std(da_o, ddof=1) > 1e-12 else np.nan,
            })
        pd.DataFrame(c_sum).to_csv(HERE / "PART_C_MNAR_FORENSICS_SUMMARY.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 110: Policy Forensics & Transfer Standardization Ablation.")
    parser.add_argument("--part", choices=("all", "A", "B", "C"), default="all")
    parser.add_argument("--stage", type=str, default=None, help="Run single isolated stage: A:<task>, B:<dir>, C:<stage_tag>")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()

    write_seal110()
    if args.seal:
        print("[Run110] SEAL110 written.", flush=True)
        return
    if args.summarize_only:
        export_all_110()
        print("[Run110] Summarized completed outputs.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Run110] Device={device}", flush=True)

    if args.stage is not None:
        kind, target = args.stage.split(":", 1)
        if kind == "A":
            run_part_a_task(target, device)
        elif kind == "B":
            run_part_b_dir(target, device)
        elif kind == "C":
            run_part_c_stage(target, device)
        else:
            raise ValueError(f"Unknown stage {args.stage!r}")
        export_all_110()
        return

    if args.part in ("all", "A"):
        for tk in PART_A_TASKS:
            run_part_a_task(tk, device)
    if args.part in ("all", "B"):
        for dr in PART_B_DIRS:
            run_part_b_dir(dr, device)
    if args.part in ("all", "C"):
        for a in PART_C_ALPHAS:
            run_part_c_stage(f"synth_alpha{a:.1f}", device)
        run_part_c_stage("physionet", device)

    export_all_110()
    print("\n[Run110] ALL COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
