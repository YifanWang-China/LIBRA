# LIBRA

Code for **Deconfounded Bellman planning for budgeted active feature acquisition in clinical decision support**.

This repository contains official PyTorch and Python implementations of **LIBRA** (*Lagrangian Influence Bellman Resource Acquisition*), competing active feature acquisition baselines (`FixedMLP`, `EDDI-CMI`, `GDFS`, `DIME`, `AACO-kNN`, `SEFA`), synthetic and semi-synthetic ICU causal MNAR virtual-experiment generators, post-hoc logistic temperature calibration, gradient-boosted decision tree (`LightGBM` and `XGBoost`) plug-in routing, validation-locked `tau_90` spared-window safety auditing, Holm-Bonferroni multiplicity control, figure reproduction scripts, and deterministic software tests.

**No clinical data, public-dataset extracts, patient identifiers, generated result tables, or fitted model weights are distributed.** Test cases construct synthetic observations in memory and contain no patient records.

## Repository Structure

- `src/libra105.py`, `src/libra109.py`: Dual-scale feature-token cross-residual predictor, quadrature-free Hajek-Bregman functional influence potentials (Theorem 1A), propensity-free Bregman Pythagoras MNAR centroid deconfounding (Theorem 1B), Trapezoidal Area-Bellman Double-Q planner (Theorem 2), and Lagrangian shadow-price fleet router (Theorem 3).
- `src/baselines100.py`, `src/baselines105.py`: Standardized implementations of `FixedMLP`, `EDDI-CMI`, `GDFS`, `DIME`, `AACO-kNN`, and `SEFA`.
- `src/mnar_sim108.py`, `src/forensics110.py`: Controlled synthetic EHR (`alpha in {0, 1, 2, 3}`) and semi-synthetic ICU (`World A` observational replay vs. `World B` interventional `do(acquire g)`) simulation and same-predictor decoupling suites.
- `src/dataset106.py`, `src/models106.py`, `src/samepred_models107.py`, `src/transfer_data107.py`: Read-only clinical cohort loaders across 75,482 ICU admissions (`eicu_multicenter`, `mimic_cvicu`, and `fuwai_decompensation` for in-hospital mortality or prolonged ICU stay `>72 h`; nested `fuwai_aki_6_72h` for 6-72 h KDIGO Stage 1-3 creatinine-defined AKI), two-stage adaptive cohort allocation, and bidirectional zero-label cross-hospital covariate recalibration (`MIMIC-IV <-> eICU`).
- `src/run112.py`, `src/multiplicity112.py`: `LightGBM`/`XGBoost` cross-backbone routing, validation-locked `tau_90` no-panel and acquired-panel threshold auditing, iso-accuracy phlebotomy savings, and 18-family Holm-Bonferroni multiplicity analysis.
- `src/draw_libra_figures.py`, `src/draw_extended_data_figures.py`: Publication figure generation pipelines (`Figs. 2-6` and `Extended Data Figs. 1-4`).
- `tests/run_tests.py`: Self-contained mathematical and end-to-end verification suite.

## Installation

Use Python 3.11 or later in a clean virtual environment:

```sh
python -m venv .venv
python -m pip install -r requirements.txt
python tests/run_tests.py
```

## Input and Output Locations

Only run clinical analyses on datasets for which you hold authorized access and institutional approval (see [docs/INPUT_SCHEMA.md](docs/INPUT_SCHEMA.md)). Configure local paths via environment variables:

- `LIBRA_DATA_DIR`: root directory for benchmark datasets or authorized clinical parquet extracts (default: `data/`).
- `LIBRA_OUTPUT_DIR`: local directory for run logs and summary metrics (default: `outputs/`).

## Reproducing Experiments

```sh
# 1. Controlled synthetic & semi-synthetic causal MNAR interventions (World A vs. World B)
python src/run108.py

# 2. Public active-acquisition benchmarks (10 untouched blind seeds: Seeds 5-9 & Seeds 10-14)
python src/run109.py
python src/run111.py

# 3. Transnational clinical cohorts, predictor decoupling, zero-label transfer & GBDT safety audit
#    (requires authorized local extracts under LIBRA_DATA_DIR)
python src/run106.py
python src/run107.py
python src/run110.py
python src/run112.py
```

## License

Released under the [MIT License](LICENSE).
