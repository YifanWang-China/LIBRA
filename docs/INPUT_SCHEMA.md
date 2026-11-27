# Input Data Schema and Governance

No clinical data, public-dataset extracts, patient identifiers, or fitted model weights are distributed in this repository.

## 1. Public Active Feature Acquisition Benchmarks
Public benchmark loaders (`src/datasets100.py`) read standard tabular benchmarks (`Syn1`, `CUBE-NM`, `Housing`, `Bank Marketing`, `MiniBooNE`, `PhysioNet 2012`, `NHANES Diabetes`) from `${LIBRA_DATA_DIR}` (default: `./data/`). Synthetic benchmarks (`Syn1`, `CUBE-NM`) and causal MNAR simulations (`src/mnar_sim108.py`) generate deterministic synthetic tensors directly in memory without external files.

## 2. Critical-Care Cohort Schema (MIMIC-IV, eICU, and Specialist Perioperative Cohorts)
Authorized clinical cohort loaders (`src/dataset106.py`, `src/transfer_data107.py`) operate strictly read-only on de-identified local parquet tables under `${LIBRA_DATA_DIR}`:
- `windows.parquet`: window-level baseline covariates (`< window_start_h`), anonymous stay/hospital cluster indices, and binary outcome labels (`event`: in-hospital mortality or ICU length of stay `>72 h` for `eicu_multicenter`, `mimic_cvicu`, and `fuwai_decompensation`; incident 6-72 h KDIGO Stage 1-3 creatinine-defined AKI for the nested 0-6 h landmark cohort `fuwai_aki_6_72h`).
- `events.parquet`: timestamped analyte measurements restricted to the first verified specimen report per `(stay_index, window, panel)` (or first recorded window value per analyte in MIMIC-IV/eICU).
- `reports.parquet`: panel-level historical availability indicators (`M_g in {0, 1}`).

All stay and hospital identifiers are mapped immediately to zero-based anonymous integer cluster indices in RAM for cluster-bootstrap inference and are never written to disk.
