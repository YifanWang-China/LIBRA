<p align="center">
  <img src="assets/libra_hero_animated.svg" alt="LIBRA Animated Hero Banner" width="100%"/>
</p>

<h1 align="center">LIBRA: Deconfounded Bellman Planning for Budgeted Active Feature Acquisition</h1>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-23456E?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.1+"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-247868?style=flat-square" alt="MIT License"/></a>
  <a href="data/public_benchmarks/DATASET_MANIFEST.json"><img src="https://img.shields.io/badge/Public%20Datasets-Bundled%20(12.4%20MB)-B86B14?style=flat-square" alt="Bundled Datasets"/></a>
  <a href="results/paper_aggregates/"><img src="https://img.shields.io/badge/Reproducibility-1--Click%20Offline-6E4D7C?style=flat-square" alt="One-Click Reproducibility"/></a>
</p>

<p align="center">
  <a href="#-1-minute-one-click-quickstart">Quickstart</a> •
  <a href="#-key-findings">Key Findings</a> •
  <a href="#-method-overview">Method</a> •
  <a href="#-reproduction-suite">Reproduction Suite</a> •
  <a href="#-clinical-data-governance">Clinical Access</a> •
  <a href="#-citation">Citation</a>
</p>

---

> **TL;DR.** **LIBRA** (*Lagrangian Influence Bellman Resource Acquisition*) is a parameter-free, amortized reinforcement-learning framework for deciding **what** to measure, **when** to measure it, and **for whom** under strict resource budgets. By orthogonally separating true diagnostic information gain from missing-not-at-random (MNAR) clinician-ordering shortcuts, LIBRA achieves **0.0% uninformative decoy selection** under causal interventions, wins across **7 public benchmarks ($N=70$ blind runs)** at **6×–364× faster inference**, and reduces estimated ICU phlebotomy volume by **57.4%–80.4%** across **77 hospitals and 75,482 admissions** while preserving safety in spared zero-panel patients.

---

## ✨ Key Findings

| Evaluation Track | Scale & Design | Headline Result |
| :--- | :--- | :--- |
| **Public Active-Acquisition Benchmarks** | 7 datasets × 10 blind seeds ($N=70$ runs) vs. `SEFA`, `DIME`, `GDFS`, `AACO-kNN`, `EDDI-CMI`, `FixedMLP` | **#1 Macro Seq-AUC (`0.7670`)** & **#1 Shared-Quota Q50 (`0.6597`)**; beats all 7 baselines after Holm–Bonferroni correction ($P \le 0.00231$); **85.3%** of Q50 gain comes from cross-patient triage |
| **Controlled Causal MNAR Intervention** | Synthetic EHR ($\alpha \in \{0,1,2,3\}$) & PhysioNet Semi-Synth (`World A` log vs. `World B` `do(acquire)`) | Four strong baselines collapse in `World B` (picking uninformative decoys **80.3%–100%** at step 1); **LIBRA selects 0.0% decoys** (`AUROC = 0.8100`) |
| **Multicentre Clinical Blood Stewardship** | 77 hospitals, 75,482 ICU admissions (`Fuwai Hospital` 2022→2023 + `MIMIC-IV` + 14 unseen `eICU` hospitals) | **-57.4% to -80.4%** estimated phlebotomy volume (`8.52 → 1.67 ml/window` on Fuwai; `7.51 → 1.98 ml` on MIMIC-CVICU) with `#1` single-seed AUROC & AUPRC across all 4 tasks at $B=1.0$ |
| **Safety & Multiplicity Audit** | Validation-locked $\tau_{90}$ across `34.3%–43.2%` spared ($0\text{ ml}$) windows; 18 families (326 tests) | Missed-event rate matches `FullOracle` (`< 0.8 / 1,000` difference, $P \ge 0.100$); **185/326** tests remain significant after Holm–Bonferroni correction |

---

## 🧠 Method Overview

<p align="center">
  <img src="assets/libra_pipeline_overview.svg" alt="LIBRA Three-Pillar Architecture" width="100%"/>
</p>

1. **Martingale-Deconfounded Hájek–Bregman Decomposition (Theorem 1A/1B).** In clinical logs, missingness $M_g$ is confounded by unmeasured bedside clinician suspicion. Using the Bregman Pythagoras identity, LIBRA estimates the conditional posterior centroid $\bar{p}_g(x_O) = \mathbb{E}[p(X_{O\cup\{g\}}) \mid x_O, M_g = 1]$ and isolates the intrinsic diagnostic divergence $D_J(p^+ \parallel \bar{p}_g(x_O))$ orthogonal to the MNAR ordering shortcut $D_J(\bar{p}_g(x_O) \parallel p(x_O))$.
2. **Scale-Aligned Trapezoidal Double-Q Bellman Backup (Theorem 2A/2B).** Exact area weights $(k - s + 0.5)/k$ eliminate discount-factor tuning and evaluate all candidate measurements in a **single $O(G)$ forward pass (`< 0.5 ms/sample`)**.
3. **Two-Round Lagrangian Cohort Allocator (Theorem 3).** Allocates shared ward budgets $\sum_{i,g} c_g a_{i,g} \le B N$ across patients in one or two adaptive rounds, sparing low-utility windows from unnecessary venipuncture.

---

## 🚀 1-Minute One-Click Quickstart

**All 7 public benchmarks are bundled directly in [`data/public_benchmarks/`](data/public_benchmarks/) (~12.4 MB lossless `.npz` + deterministic generators)**—no external downloads, Google Drive links, or manual preprocessing required.

```bash
git clone https://github.com/YifanWang-China/LIBRA.git
cd LIBRA
pip install -r requirements.txt

# One-click offline quickstart (~45 seconds):
# 1) Verifies SHA-256 of all bundled datasets
# 2) Verifies sealed NMI paper aggregate tables & 326-test Holm-Bonferroni audit
# 3) Trains & evaluates LIBRA end-to-end on Syn1
# 4) Runs live Causal MNAR (World A -> World B) 0% decoy test
# 5) Runs synthetic 4-panel ICU ward blood-stewardship & tau_90 safety demo
python reproduce.py --suite quickstart
```

---

## 🧪 Reproduction Suite

| Command | What It Reproduces |
| :--- | :--- |
| `python scripts/verify_data.py` | Verifies SHA-256 checksums and loads all 7 bundled public benchmarks (`syn1`, `cube_nm`, `housing`, `bank`, `miniboone`, `physionet`, `diabetes`) |
| `python reproduce.py --suite verify_paper` | Verifies all sealed aggregate tables in [`results/paper_aggregates/`](results/paper_aggregates/) |
| `python reproduce.py --suite public --datasets syn1 cube_nm housing bank miniboone physionet diabetes --seeds 5 6 7 8 9 10 11 12 13 14` | Full 7-dataset × 10-blind-seed Sequential AFA & Shared-Quota reproduction |
| `python reproduce.py --suite mnar --alphas 0 1 2 3 --seeds 0 1 2 3 4` | Full controlled Causal MNAR (`World A` vs `World B`) reproduction |
| `python reproduce.py --suite clinical_demo` | Standalone synthetic 4-panel ICU ward blood-stewardship & validation-locked $\tau_{90}$ safety audit |

<details>
<summary><b>Minimal Python API Example</b></summary>

```python
import torch
from libra import load_public_benchmark, fit_libra_v11, evaluate_sequential_and_quota

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
split = load_public_benchmark("syn1", split_seed=5, allow_test=True)
model = fit_libra_v11(split, seed=5, device=device, double_q=True)
metrics = evaluate_sequential_and_quota(model, split, device=device)

print(f"Seq-AUC={metrics['seq_auc']:.4f} | Q50={metrics['shared_quota']['quotas']['q50']['metric']:.4f}")
```

</details>

---

## 📊 Benchmark & Clinical Summary

<details>
<summary><b>Click to expand: N = 70 Pooled Public Benchmarks & Causal MNAR World-B Tables</b></summary>

### 7 Public Benchmarks × 10 Blind Seeds ($N = 70$ Paired Runs)
| Method | Macro Seq-AUC | Macro Q50 | Macro Final | Inference Time |
| :--- | :---: | :---: | :---: | :---: |
| **LIBRA (Ours)** | **0.7670** | **0.6597** | **0.8625** | **0.28 ms** |
| SEFA (ICML'25) | 0.7637 | 0.6409 | 0.8588 | 1.67 ms |
| GDFS (ICML'23) | 0.7556 | 0.6258 | 0.8511 | 0.44 ms |
| AACO-kNN (ICML'24) | 0.7514 | 0.6313 | 0.8485 | 35.1 ms |
| DIME (ICLR'24) | 0.7429 | 0.6143 | 0.8380 | 0.45 ms |
| EDDI-CMI (ICML'19) | 0.7347 | 0.6203 | 0.8439 | 101.6 ms |
| FixedMLP | 0.7330 | 0.6152 | 0.8383 | 0.14 ms |

### Causal MNAR Intervention ($\alpha = 3.0$, Identical Stage-1 Predictor)
| Policy | World-A Retrospective AUROC | World-B Interventional AUROC | Step-1 Decoy Rate |
| :--- | :---: | :---: | :---: |
| **LIBRA (Deconfounded)** | 0.761 | **0.8100** | **0.0%** |
| LIBRA (NoDeconf) | 0.785 | 0.7640 | 80.3% |
| DIME Policy | 0.791 | 0.7285 | 100.0% |

</details>

---

## 🔒 Clinical Data Governance

Consistent with institutional ethics approvals and PhysioNet data-use agreements, **no patient-level clinical records, identifiers, or fitted clinical model weights are redistributed in this repository**:
- **MIMIC-IV (v2.2)** & **eICU-CRD (v2.0)**: Credentialed access via [PhysioNet](https://physionet.org/) under the PhysioNet Credentialed Health Data Use Agreement (eICU-CRD is certified HIPAA Safe Harbor de-identified, Privacert Certification No. 1031219-2).
- **Fuwai Hospital Perioperative Cohorts**: Approved by the Ethics Committee of Fuwai Hospital, CAMS & PUMC (**Approval No. 2023-2164**). De-identified analytical access requests may be directed to Zhou Zhou (`zhouzhou@fuwaihospital.org`) or Chenzhong Li (`lichenzhong@cuhk.edu.cn`) subject to institutional ethics review and data-use agreements.

---

## 📁 Repository Structure

```text
LIBRA/
├── assets/
│   ├── libra_hero_animated.svg        # Animated cartoon/vector SVG header
│   └── libra_pipeline_overview.svg    # Three-pillar architecture schematic
├── data/public_benchmarks/            # Bundled lossless .npz benchmarks + SHA-256 manifest
├── libra/
│   ├── core.py                        # Predictor, ExactFunctionalInfluence, Double-Q Bellman, Allocator
│   ├── datasets.py                    # Offline benchmark loaders & deterministic generators
│   ├── preprocessing.py               # Standardizer & VectorEmpiricalCDF
│   ├── evaluation.py                  # Sequential AFA & Shared-Quota harness
│   ├── mnar.py                        # Causal MNAR World A vs World B suite
│   ├── clinical_demo.py               # Synthetic 4-panel ICU stewardship & tau_90 safety audit
│   └── third_party/sefa/              # MIT-licensed baseline modules (Norcliffe et al., 2025)
├── results/paper_aggregates/          # Sealed privacy-safe aggregate CSV tables
├── scripts/verify_data.py             # Dataset integrity & shape verifier
├── reproduce.py                       # One-click CLI entrypoint
├── pyproject.toml / requirements.txt
└── CITATION.cff / LICENSE
```

---

## 📖 Citation

```bibtex
@article{wang2026libra,
  title   = {Deconfounded Bellman planning for budgeted active feature acquisition in clinical decision support},
  author  = {Wang, Yifan and Li, Yiming and Zhou, Zhou and Li, Chenzhong},
  year    = {2026},
  url     = {https://github.com/YifanWang-China/LIBRA}
}
```
