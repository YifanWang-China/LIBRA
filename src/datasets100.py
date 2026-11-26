"""Clean, leak-free public benchmark loaders for Experiment 100 (SCOPE-AFA).

Covers 7 official AFA benchmarks from local SHA-pinned sources (zero internet needed):
  1. syn1      (SEFA ICML 2025: 11 features, 2 classes, AUROC — nonlinear switch)
  2. cube_nm   (AFABench KDD 2026: 55 features / 51 grouped actions, 8 classes, Accuracy)
  3. bank      (SEFA ICML 2025: 15 mixed con+cat features, 2 classes, AUROC)
  4. housing   (SEFA ICML 2025: 8 features, 4 classes, Accuracy)
  5. miniboone (SEFA ICML 2025: 20 features, 2 classes, AUROC)
  6. physionet (AFABench KDD 2026: 41 ICU clinical/lab features, 2 classes, AUROC)
  7. diabetes  (AFABench KDD 2026: 45 NHANES clinical/lab features, 3 classes, Accuracy)

CRITICAL ANTI-LEAKAGE CONTRACT:
  - All scalers (Standardizer & VectorEmpiricalCDF) fit STRICTLY on X_train (with M_train).
  - When allow_test=False (default during development/validation checks), test tensors are withheld.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from dataclasses import dataclass
from pathlib import Path
import sys
import tarfile

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORKSPACE = ROOT.parent
SEFA_REPO = WORKSPACE / "cost_aware_reference_code" / "sefa_3af8da2c"
AFA_REPO = WORKSPACE / "cost_aware_reference_code" / "afabench_8ebf5e9f"

for _p in (str(SEFA_REPO), str(AFA_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from datasets.preprocessing_utils import Standardizer, VectorEmpiricalCDF  # noqa: E402
except ImportError:
    class Standardizer:
        def __init__(self) -> None:
            self.mean = torch.zeros(1)
            self.std = torch.ones(1)

        def fit(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> "Standardizer":
            if mask is None:
                self.mean = x.mean(dim=0)
                self.std = x.std(dim=0, unbiased=False).clamp_min(1e-6)
            else:
                cnt = mask.sum(dim=0).clamp_min(1.0)
                self.mean = (x * mask).sum(dim=0) / cnt
                var = (((x - self.mean) * mask) ** 2).sum(dim=0) / cnt
                self.std = torch.sqrt(var.clamp_min(1e-12)).clamp_min(1e-6)
            return self

        def transform(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            out = (x - self.mean.to(x.device)) / self.std.to(x.device)
            return out * mask if mask is not None else out

    class VectorEmpiricalCDF:
        def __init__(self, num_bins: int = 200, **kwargs) -> None:
            self.num_bins = num_bins
            self.knots: torch.Tensor | None = None

        def fit(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> "VectorEmpiricalCDF":
            q = torch.linspace(0.0, 1.0, self.num_bins + 1, device=x.device, dtype=x.dtype)
            cols = []
            for j in range(x.shape[1]):
                vals = x[:, j] if mask is None else x[mask[:, j] > 0.5, j]
                if vals.numel() == 0:
                    cols.append(torch.zeros(self.num_bins + 1, device=x.device, dtype=x.dtype))
                else:
                    cols.append(torch.quantile(vals, q))
            self.knots = torch.stack(cols, dim=1)
            return self

        def transform(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            assert self.knots is not None
            knots = self.knots.to(x.device)
            out = torch.zeros_like(x)
            for j in range(x.shape[1]):
                idx = torch.searchsorted(knots[:, j].contiguous(), x[:, j].contiguous()).clamp(0, self.num_bins)
                out[:, j] = idx.to(x.dtype) / float(self.num_bins)
            return out * mask if mask is not None else out



@dataclass
class BenchmarkSplit:
    name: str
    metric: str                 # "auroc" or "accuracy"
    num_con: int
    num_cat: int
    most_categories: int
    out_dim: int
    groups: tuple[tuple[int, ...], ...]   # action -> tuple of feature column indices
    costs: np.ndarray                     # cost per action group (len == len(groups))
    max_budget: int                       # sequential curve horizon (number of group acquisitions)
    sefa_config_num: int                  # published ICML 2025 Table 17 config for SEFA
    dime_config_num: int                  # published ICML 2025 Table 17 config for DIME
    gdfs_config_num: int                  # published ICML 2025 Table 17 config for GDFS
    fixed_config_num: int                 # published ICML 2025 Table 17 config for FixedMLP
    X_train_std: torch.Tensor
    X_val_std: torch.Tensor
    X_test_std: torch.Tensor | None
    X_train_cdf: torch.Tensor
    X_val_cdf: torch.Tensor
    X_test_cdf: torch.Tensor | None
    y_train: torch.Tensor
    y_val: torch.Tensor
    y_test: torch.Tensor | None
    M_train: torch.Tensor
    M_val: torch.Tensor
    M_test: torch.Tensor | None


def _fit_transforms(
    X_tr: torch.Tensor, X_va: torch.Tensor, X_te: torch.Tensor,
    M_tr: torch.Tensor, M_va: torch.Tensor, M_te: torch.Tensor,
    num_con: int, num_cat: int, seed: int,
    num_bins: int = 200, size_normal: float = 1e-5, ratio_uniform: float = 0.05,
):
    """Fit Standardizer and VectorEmpiricalCDF strictly on X_train continuous columns."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 77)
        if num_con > 0:
            xc_tr, xc_va, xc_te = X_tr[:, :num_con].clone(), X_va[:, :num_con].clone(), X_te[:, :num_con].clone()
            mc_tr, mc_va, mc_te = M_tr[:, :num_con], M_va[:, :num_con], M_te[:, :num_con]
            mc_tr_opt = None if torch.all(mc_tr == 1.0) else mc_tr

            std = Standardizer()
            std.fit(xc_tr, mc_tr_opt)
            std.mean = torch.nan_to_num(std.mean, nan=0.0, posinf=0.0, neginf=0.0)
            std.std = torch.where((~torch.isfinite(std.std)) | (std.std < 1e-6), torch.ones_like(std.std), std.std)
            s_tr = torch.nan_to_num(std.transform(xc_tr, mc_tr), nan=0.0, posinf=0.0, neginf=0.0) * mc_tr
            s_va = torch.nan_to_num(std.transform(xc_va, mc_va), nan=0.0, posinf=0.0, neginf=0.0) * mc_va
            s_te = torch.nan_to_num(std.transform(xc_te, mc_te), nan=0.0, posinf=0.0, neginf=0.0) * mc_te

            # Ensure columns with <2 observed training values don't break VectorEmpiricalCDF
            xc_tr_safe = xc_tr.clone()
            mc_fit = mc_tr_opt
            if mc_tr_opt is not None:
                sparse_cols = (mc_tr.sum(dim=0) < 4)
                if sparse_cols.any():
                    mc_fit = mc_tr.clone()
                    mc_fit[:8, sparse_cols] = 1.0
                    xc_tr_safe[:8, sparse_cols] = torch.linspace(-1.0, 1.0, 8, device=xc_tr.device).unsqueeze(1)
            cdf = VectorEmpiricalCDF(num_bins=min(num_bins, len(xc_tr_safe)),
                                     size_normal=size_normal, ratio_uniform=ratio_uniform)
            cdf.fit(xc_tr_safe, mc_fit)
            c_tr = cdf.transform(xc_tr, mc_tr)
            c_va = cdf.transform(xc_va, mc_va)
            c_te = cdf.transform(xc_te, mc_te)
            # Guard any extreme boundary slopes
            for t_c, t_s, m_t in ((c_tr, s_tr, mc_tr), (c_va, s_va, mc_va), (c_te, s_te, mc_te)):
                bad = ~torch.isfinite(t_c)
                if bad.any():
                    t_c[bad] = torch.clamp(t_s[bad], -5.0, 5.0)
                t_c.mul_(m_t)
        else:
            s_tr = c_tr = torch.empty((len(X_tr), 0), dtype=torch.float32)
            s_va = c_va = torch.empty((len(X_va), 0), dtype=torch.float32)
            s_te = c_te = torch.empty((len(X_te), 0), dtype=torch.float32)

        if num_cat > 0:
            cat_tr = X_tr[:, num_con:].float()
            cat_va = X_va[:, num_con:].float()
            cat_te = X_te[:, num_con:].float()
            s_tr = torch.cat([s_tr, cat_tr], dim=1)
            s_va = torch.cat([s_va, cat_va], dim=1)
            s_te = torch.cat([s_te, cat_te], dim=1)
            c_tr = torch.cat([c_tr, cat_tr], dim=1)
            c_va = torch.cat([c_va, cat_va], dim=1)
            c_te = torch.cat([c_te, cat_te], dim=1)

    return s_tr.float(), s_va.float(), s_te.float(), c_tr.float(), c_va.float(), c_te.float()


def _generate_cube_nm(
    n_samples: int,
    seed: int,
    n_contexts: int = 5,
    block_size: int = 10,
    context_feature_std: float = 0.1,
    informative_feature_std: float = 0.3,
    non_informative_feature_mean: float = 0.5,
    non_informative_feature_std: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact bit-identical pure-PyTorch generator matching AFABench CubeNMDataset."""
    gen = torch.Generator().manual_seed(seed)
    context = torch.randint(0, n_contexts, (n_samples,), generator=gen)
    context_onehot = F_onehot = torch.nn.functional.one_hot(context, num_classes=n_contexts).float()
    context_feat = F_onehot + torch.normal(
        mean=0.0, std=context_feature_std, size=(n_samples, n_contexts), generator=gen
    )
    y_int = torch.randint(0, 8, (n_samples,), generator=gen)
    binary_codes = torch.stack(
        [torch.tensor([int(b) for b in format(i, "03b")]) for i in range(8)], dim=0
    ).flip(-1)
    blocks = torch.stack(
        [
            torch.normal(
                mean=non_informative_feature_mean,
                std=non_informative_feature_std,
                size=(n_samples, block_size),
                generator=gen,
            )
            for _ in range(n_contexts)
        ],
        dim=1,
    )
    for i in range(n_samples):
        ctx = int(context[i].item())
        label = int(y_int[i].item())
        bin_code = binary_codes[label].float()
        insert_idx = [(label + j) % block_size for j in range(3)]
        noise = torch.normal(mean=0.0, std=informative_feature_std, size=(3,), generator=gen)
        blocks[i, ctx, insert_idx] = bin_code + noise
    features = torch.cat([context_feat, blocks.view(n_samples, -1)], dim=1)
    return features.float(), y_int.long()


def load_benchmark(name: str, split_seed: int = 0, allow_test: bool = False) -> BenchmarkSplit:
    """Load one of the 7 public benchmarks with deterministic split and train-only scaling."""
    key = name.lower().strip()

    if key == "syn1":
        rng = np.random.default_rng(8139 + 1000 * split_seed)
        # Official SEFA Syn1: 11 features, switch on x_10 < 0 between 4*x0*x1 and 1.2*sum(x2..x5^2)-4.2
        n_tr, n_va, n_te = 15000, 3000, 5000
        n_tot = n_tr + n_va + n_te
        x = rng.normal(size=(n_tot, 11)).astype(np.float32)
        syn1_l = 4.0 * x[:, 0] * x[:, 1]
        syn2_l = 1.2 * np.sum(x[:, 2:6] ** 2, axis=-1) - 4.2
        sw = (x[:, 10] < 0).astype(np.float32)
        logit = sw * syn1_l + (1.0 - sw) * syn2_l
        prob = 1.0 / (1.0 + np.exp(logit))
        y = rng.binomial(1, prob, size=n_tot).astype(np.int64)
        X = torch.from_numpy(x)
        Y = torch.from_numpy(y)
        M = torch.ones_like(X)
        tr, va, te = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, n_tot)
        groups = tuple((j,) for j in range(11))
        s_tr, s_va, s_te, c_tr, c_va, c_te = _fit_transforms(
            X[tr], X[va], X[te], M[tr], M[va], M[te], 11, 0, 8139 + split_seed,
            size_normal=0.0, ratio_uniform=0.0,
        )
        return BenchmarkSplit(
            name="syn1", metric="auroc", num_con=11, num_cat=0, most_categories=0, out_dim=2,
            groups=groups, costs=np.ones(11), max_budget=8,
            sefa_config_num=4, dime_config_num=5, gdfs_config_num=9, fixed_config_num=7,
            X_train_std=s_tr, X_val_std=s_va, X_test_std=s_te if allow_test else None,
            X_train_cdf=c_tr, X_val_cdf=c_va, X_test_cdf=c_te if allow_test else None,
            y_train=Y[tr], y_val=Y[va], y_test=Y[te] if allow_test else None,
            M_train=M[tr], M_val=M[va], M_test=M[te] if allow_test else None,
        )

    if key == "cube_nm":
        n_tr, n_va, n_te = 6000, 1500, 4000
        x_tv, y_tv = _generate_cube_nm(n_samples=n_tr + n_va, seed=100101 + 17 * split_seed)
        x_te, y_te = _generate_cube_nm(n_samples=n_te, seed=200201 + 17 * split_seed)
        X_tr, X_va, X_te = x_tv[:n_tr], x_tv[n_tr:], x_te
        Y_tr, Y_va, Y_te = y_tv[:n_tr], y_tv[n_tr:], y_te
        M_tr, M_va, M_te = torch.ones_like(X_tr), torch.ones_like(X_va), torch.ones_like(X_te)
        groups = (tuple(range(5)),) + tuple((j,) for j in range(5, 55))
        s_tr, s_va, s_te, c_tr, c_va, c_te = _fit_transforms(
            X_tr, X_va, X_te, M_tr, M_va, M_te, 55, 0, 100101 + split_seed,
            size_normal=0.0, ratio_uniform=0.0,
        )
        return BenchmarkSplit(
            name="cube_nm", metric="accuracy", num_con=55, num_cat=0, most_categories=0, out_dim=8,
            groups=groups, costs=np.ones(51), max_budget=6,
            sefa_config_num=5, dime_config_num=4, gdfs_config_num=6, fixed_config_num=3,
            X_train_std=s_tr, X_val_std=s_va, X_test_std=s_te if allow_test else None,
            X_train_cdf=c_tr, X_val_cdf=c_va, X_test_cdf=c_te if allow_test else None,
            y_train=Y_tr, y_val=Y_va, y_test=Y_te if allow_test else None,
            M_train=M_tr, M_val=M_va, M_test=M_te if allow_test else None,
        )

    if key == "housing":
        tgz_path = WORKSPACE / "cost_aware_runtime" / "061_external_transfer" / "sources" / "cal_housing.tgz"
        with tarfile.open(tgz_path, mode="r:gz") as archive:
            with archive.extractfile("CaliforniaHousing/cal_housing.data") as f:
                raw = pd.read_csv(f, header=None, dtype=np.float64).to_numpy()
        lon, lat, age, rooms, bedrooms, pop, households, income, usd = raw.T
        X_np = np.column_stack((income, age, rooms / households, bedrooms / households,
                                pop, pop / households, lat, lon)).astype(np.float32)
        y_np = np.searchsorted((119600, 179700, 264800, 500001), usd, side="left").astype(np.int64)
        gen = torch.Generator(device="cpu").manual_seed(2538 + 100 * split_seed)
        perm = torch.randperm(len(X_np), generator=gen)
        n_tr = int(0.8 * len(X_np))
        n_va = int(0.1 * len(X_np))
        X, Y = torch.from_numpy(X_np)[perm], torch.from_numpy(y_np)[perm]
        M = torch.ones_like(X)
        tr, va, te = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, len(X))
        groups = tuple((j,) for j in range(8))
        s_tr, s_va, s_te, c_tr, c_va, c_te = _fit_transforms(
            X[tr], X[va], X[te], M[tr], M[va], M[te], 8, 0, 2538 + split_seed,
            size_normal=1e-5, ratio_uniform=0.05,
        )
        return BenchmarkSplit(
            name="housing", metric="accuracy", num_con=8, num_cat=0, most_categories=0, out_dim=4,
            groups=groups, costs=np.ones(8), max_budget=8,
            sefa_config_num=7, dime_config_num=6, gdfs_config_num=5, fixed_config_num=7,
            X_train_std=s_tr, X_val_std=s_va, X_test_std=s_te if allow_test else None,
            X_train_cdf=c_tr, X_val_cdf=c_va, X_test_cdf=c_te if allow_test else None,
            y_train=Y[tr], y_val=Y[va], y_test=Y[te] if allow_test else None,
            M_train=M[tr], M_val=M[va], M_test=M[te] if allow_test else None,
        )

    if key == "bank":
        csv_path = (WORKSPACE / "cost_aware_runtime" / "public_benchmark_downloads"
                    / "bank_marketing" / "bank_original" / "bank-full.csv")
        df = pd.read_csv(csv_path, header=0, sep=";")
        y_np = (df["y"].values == "yes").astype(np.int64)
        month_map = {"jan": 0, "feb": 31, "mar": 60, "apr": 91, "may": 121, "jun": 152,
                     "jul": 182, "aug": 213, "sep": 244, "oct": 274, "nov": 305, "dec": 335}
        date = np.array([month_map[m] + d for m, d in zip(df["month"].values, df["day"].values)])
        pdays = np.where(df["pdays"].values == -1, -500, df["pdays"].values)
        X_con = np.stack([df["age"].values, df["balance"].values, df["duration"].values,
                          df["campaign"].values, df["previous"].values, date, pdays], axis=-1).astype(np.float64)
        cat_maps = [
            ("job", {"management": 0, "technician": 1, "entrepreneur": 2, "blue-collar": 3, "retired": 4,
                     "admin.": 5, "services": 6, "self-employed": 7, "unemployed": 8, "housemaid": 9,
                     "student": 10, "unknown": np.nan}),
            ("marital", {"single": 0, "married": 1, "divorced": 2}),
            ("education", {"primary": 0, "secondary": 1, "tertiary": 2, "unknown": np.nan}),
            ("default", {"no": 0, "yes": 1}),
            ("housing", {"no": 0, "yes": 1}),
            ("loan", {"no": 0, "yes": 1}),
            ("contact", {"cellular": 0, "telephone": 1, "unknown": np.nan}),
            ("poutcome", {"failure": 0, "success": 1, "unknown": 2, "other": np.nan}),
        ]
        X_cat = np.stack([np.array([mp[v] for v in df[col].values], dtype=np.float64)
                          for col, mp in cat_maps], axis=-1)
        X_raw = np.concatenate([X_con, X_cat], axis=-1)
        M_np = (1.0 - np.isnan(X_raw)).astype(np.float32)
        X_np = np.where(np.isnan(X_raw), 0.0, X_raw).astype(np.float32)
        most_cat = int(np.nanmax(X_cat)) + 1

        gen = torch.Generator(device="cpu").manual_seed(9675 + 100 * split_seed)
        perm = torch.randperm(len(X_np), generator=gen)
        n_tr, n_va = int(0.8 * len(X_np)), int(0.1 * len(X_np))
        X, Y, M = torch.from_numpy(X_np)[perm], torch.from_numpy(y_np)[perm], torch.from_numpy(M_np)[perm]
        tr, va, te = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, len(X))
        groups = tuple((j,) for j in range(15))
        s_tr, s_va, s_te, c_tr, c_va, c_te = _fit_transforms(
            X[tr], X[va], X[te], M[tr], M[va], M[te], 7, 8, 9675 + split_seed,
            size_normal=1e-5, ratio_uniform=0.05,
        )
        return BenchmarkSplit(
            name="bank", metric="auroc", num_con=7, num_cat=8, most_categories=most_cat, out_dim=2,
            groups=groups, costs=np.ones(15), max_budget=12,
            sefa_config_num=4, dime_config_num=4, gdfs_config_num=3, fixed_config_num=7,
            X_train_std=s_tr, X_val_std=s_va, X_test_std=s_te if allow_test else None,
            X_train_cdf=c_tr, X_val_cdf=c_va, X_test_cdf=c_te if allow_test else None,
            y_train=Y[tr], y_val=Y[va], y_test=Y[te] if allow_test else None,
            M_train=M[tr], M_val=M[va], M_test=M[te] if allow_test else None,
        )

    if key == "miniboone":
        csv_path = AFA_REPO / "extra" / "data" / "misc" / "miniboone.csv"
        df = pd.read_csv(csv_path)
        best_features = np.array([2, 3, 6, 14, 15, 17, 20, 21, 22, 23, 25, 26, 29,
                                  34, 39, 40, 41, 42, 43, 44])
        X_all = df.iloc[:, :50].to_numpy(dtype=np.float32)[:, best_features]
        y_all = df["Outcome"].to_numpy(dtype=np.int64)
        # Match official SEFA create_miniboone.py: all 36,499 positives + 40,000 negatives = 76,499
        rng = np.random.default_rng(4903 + 100 * split_seed)
        pos_idx = np.flatnonzero(y_all == 1)
        neg_idx = rng.permutation(np.flatnonzero(y_all == 0))[:40000]
        comb = rng.permutation(np.concatenate([pos_idx, neg_idx]))
        X_sel = X_all[comb]
        M_sel = np.ones_like(X_sel, dtype=np.float32)
        y_sel = y_all[comb]
        n_va, n_te = 10000, 10000
        n_tr = len(X_sel) - n_va - n_te
        X, Y, M = torch.from_numpy(X_sel), torch.from_numpy(y_sel), torch.from_numpy(M_sel)
        tr, va, te = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, len(X))
        groups = tuple((j,) for j in range(20))
        s_tr, s_va, s_te, c_tr, c_va, c_te = _fit_transforms(
            X[tr], X[va], X[te], M[tr], M[va], M[te], 20, 0, 4903 + split_seed,
            size_normal=1e-5, ratio_uniform=0.05,
        )
        return BenchmarkSplit(
            name="miniboone", metric="auroc", num_con=20, num_cat=0, most_categories=0, out_dim=2,
            groups=groups, costs=np.ones(20), max_budget=12,
            sefa_config_num=7, dime_config_num=4, gdfs_config_num=2, fixed_config_num=7,
            X_train_std=s_tr, X_val_std=s_va, X_test_std=s_te if allow_test else None,
            X_train_cdf=c_tr, X_val_cdf=c_va, X_test_cdf=c_te if allow_test else None,
            y_train=Y[tr], y_val=Y[va], y_test=Y[te] if allow_test else None,
            M_train=M[tr], M_val=M[va], M_test=M[te] if allow_test else None,
        )

    if key == "physionet":
        csv_path = AFA_REPO / "extra" / "data" / "misc" / "physionet.csv"
        df = pd.read_csv(csv_path)
        X_raw = df.iloc[:, :-1].to_numpy(dtype=np.float32)
        y_raw = df.iloc[:, -1].to_numpy(dtype=np.int64)
        M_raw = (1.0 - np.isnan(X_raw)).astype(np.float32)
        X_raw = np.where(np.isnan(X_raw), 0.0, X_raw).astype(np.float32)
        rng = np.random.default_rng(2012 + 100 * split_seed)
        perm = rng.permutation(len(X_raw))
        n_tr, n_va = int(0.6 * len(X_raw)), int(0.2 * len(X_raw))
        X, Y, M = torch.from_numpy(X_raw[perm]), torch.from_numpy(y_raw[perm]), torch.from_numpy(M_raw[perm])
        tr, va, te = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, len(X))
        groups = tuple((j,) for j in range(X.shape[1]))
        s_tr, s_va, s_te, c_tr, c_va, c_te = _fit_transforms(
            X[tr], X[va], X[te], M[tr], M[va], M[te], X.shape[1], 0, 2012 + split_seed,
            size_normal=1e-5, ratio_uniform=0.05,
        )
        return BenchmarkSplit(
            name="physionet", metric="auroc", num_con=X.shape[1], num_cat=0, most_categories=0, out_dim=2,
            groups=groups, costs=np.ones(X.shape[1]), max_budget=15,
            sefa_config_num=7, dime_config_num=4, gdfs_config_num=3, fixed_config_num=7,
            X_train_std=s_tr, X_val_std=s_va, X_test_std=s_te if allow_test else None,
            X_train_cdf=c_tr, X_val_cdf=c_va, X_test_cdf=c_te if allow_test else None,
            y_train=Y[tr], y_val=Y[va], y_test=Y[te] if allow_test else None,
            M_train=M[tr], M_val=M[va], M_test=M[te] if allow_test else None,
        )

    if key == "diabetes":
        csv_path = AFA_REPO / "extra" / "data" / "misc" / "diabetes.csv"
        df = pd.read_csv(csv_path)
        X_raw = df.iloc[:, :-1].to_numpy(dtype=np.float32)
        y_raw = df.iloc[:, -1].to_numpy(dtype=np.int64)
        M_raw = (1.0 - np.isnan(X_raw)).astype(np.float32)
        X_raw = np.where(np.isnan(X_raw), 0.0, X_raw).astype(np.float32)
        rng = np.random.default_rng(4242 + 100 * split_seed)
        perm = rng.permutation(len(X_raw))
        # Subsample 30k train / 5k val / 10k test for crisp fast multi-seed parity across all methods
        perm = perm[:45000]
        n_tr, n_va = 30000, 5000
        X, Y, M = torch.from_numpy(X_raw[perm]), torch.from_numpy(y_raw[perm]), torch.from_numpy(M_raw[perm])
        tr, va, te = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, len(X))
        groups = tuple((j,) for j in range(X.shape[1]))
        s_tr, s_va, s_te, c_tr, c_va, c_te = _fit_transforms(
            X[tr], X[va], X[te], M[tr], M[va], M[te], X.shape[1], 0, 4242 + split_seed,
            size_normal=1e-5, ratio_uniform=0.05,
        )
        return BenchmarkSplit(
            name="diabetes", metric="accuracy", num_con=X.shape[1], num_cat=0, most_categories=0, out_dim=3,
            groups=groups, costs=np.ones(X.shape[1]), max_budget=15,
            sefa_config_num=7, dime_config_num=6, gdfs_config_num=5, fixed_config_num=7,
            X_train_std=s_tr, X_val_std=s_va, X_test_std=s_te if allow_test else None,
            X_train_cdf=c_tr, X_val_cdf=c_va, X_test_cdf=c_te if allow_test else None,
            y_train=Y[tr], y_val=Y[va], y_test=Y[te] if allow_test else None,
            M_train=M[tr], M_val=M[va], M_test=M[te] if allow_test else None,
        )

    raise ValueError(f"Unknown benchmark {name!r}")
