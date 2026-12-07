"""Self-contained public benchmark loaders and deterministic synthetic generators.

All 5 tabular public benchmarks are bundled as lossless compressed `.npz` archives
in `data/public_benchmarks/`, and `syn1` / `cube_nm` are deterministically generated
in-memory, enabling 100% offline one-click reproduction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from libra.preprocessing import Standardizer, VectorEmpiricalCDF

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "public_benchmarks"

PUBLIC_BENCHMARKS = (
    "syn1",
    "cube_nm",
    "housing",
    "bank",
    "miniboone",
    "physionet",
    "diabetes",
)


@dataclass
class BenchmarkSplit:
    name: str
    metric: str  # "auroc" or "accuracy"
    num_con: int
    num_cat: int
    most_categories: int
    out_dim: int
    groups: Tuple[Tuple[int, ...], ...]
    costs: np.ndarray
    max_budget: int
    sefa_config_num: int
    dime_config_num: int
    gdfs_config_num: int
    fixed_config_num: int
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
    split_seed: int = 5


def _fit_transforms(
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    X_te: torch.Tensor,
    M_tr: torch.Tensor,
    M_va: torch.Tensor,
    M_te: torch.Tensor,
    num_con: int,
    num_cat: int,
    seed: int,
    num_bins: int = 200,
    size_normal: float = 1e-5,
    ratio_uniform: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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

            xc_tr_safe = xc_tr.clone()
            mc_fit = mc_tr_opt
            if mc_tr_opt is not None:
                sparse_cols = mc_tr.sum(dim=0) < 4
                if sparse_cols.any():
                    mc_fit = mc_tr.clone()
                    mc_fit[:8, sparse_cols] = 1.0
                    xc_tr_safe[:8, sparse_cols] = torch.linspace(-1.0, 1.0, 8, device=xc_tr.device).unsqueeze(1)
            cdf = VectorEmpiricalCDF(
                num_bins=min(num_bins, len(xc_tr_safe)),
                size_normal=size_normal,
                ratio_uniform=ratio_uniform,
            )
            cdf.fit(xc_tr_safe, mc_fit)
            c_tr = cdf.transform(xc_tr, mc_tr)
            c_va = cdf.transform(xc_va, mc_va)
            c_te = cdf.transform(xc_te, mc_te)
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact deterministic pure-PyTorch generator matching AFABench CubeNMDataset."""
    gen = torch.Generator().manual_seed(seed)
    context = torch.randint(0, n_contexts, (n_samples,), generator=gen)
    context_onehot = torch.nn.functional.one_hot(context, num_classes=n_contexts).float()
    context_feat = context_onehot + torch.normal(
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


def load_public_benchmark(
    name: str,
    split_seed: int = 5,
    allow_test: bool = True,
    data_dir: Path | None = None,
) -> BenchmarkSplit:
    """Load one of the 7 public active-acquisition benchmarks."""
    key = name.lower()
    ddir = data_dir or DATA_DIR

    if key == "syn1":
        rng = np.random.default_rng(8139 + 1000 * split_seed)
        n_tr, n_va, n_te = 15000, 3000, 5000
        n_tot = n_tr + n_va + n_te
        x = rng.normal(size=(n_tot, 11)).astype(np.float32)
        syn1_l = 4.0 * x[:, 0] * x[:, 1]
        syn2_l = 1.2 * np.sum(x[:, 2:6] ** 2, axis=-1) - 4.2
        sw = (x[:, 10] < 0).astype(np.float32)
        logit = sw * syn1_l + (1.0 - sw) * syn2_l
        prob = 1.0 / (1.0 + np.exp(logit))
        y = rng.binomial(1, prob, size=n_tot).astype(np.int64)
        X, Y = torch.from_numpy(x), torch.from_numpy(y)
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
            split_seed=int(split_seed),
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
            split_seed=int(split_seed),
        )

    if key == "housing":
        npz = np.load(ddir / "cal_housing.npz")
        raw = npz["raw"]
        lon, lat, age, rooms, bedrooms, pop, households, income, usd = raw.T
        X_np = np.column_stack((
            income, age, rooms / households, bedrooms / households,
            pop, pop / households, lat, lon,
        )).astype(np.float32)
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
            split_seed=int(split_seed),
        )

    if key == "bank":
        npz = np.load(ddir / "bank_marketing.npz")
        X_np, M_np, y_np = npz["X"], npz["M"], npz["y"]
        most_cat = int(npz["most_categories"])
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
            split_seed=int(split_seed),
        )

    if key == "miniboone":
        npz = np.load(ddir / "miniboone.npz")
        X_all, y_all = npz["X"], npz["y"]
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
            split_seed=int(split_seed),
        )

    if key == "physionet":
        npz = np.load(ddir / "physionet2012.npz")
        X_raw, M_raw, y_raw = npz["X"], npz["M"], npz["y"]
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
            split_seed=int(split_seed),
        )

    if key == "diabetes":
        npz = np.load(ddir / "nhanes_diabetes.npz")
        X_raw, M_raw, y_raw = npz["X"], npz["M"], npz["y"]
        rng = np.random.default_rng(4242 + 100 * split_seed)
        perm = rng.permutation(len(X_raw))[:45000]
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
            split_seed=int(split_seed),
        )

    raise ValueError(f"Unknown public benchmark {name!r}; expected one of {PUBLIC_BENCHMARKS}")
