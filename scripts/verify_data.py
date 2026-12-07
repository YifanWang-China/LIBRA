"""Verify SHA-256 checksums and loadability of all 7 public benchmarks."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from libra.datasets import PUBLIC_BENCHMARKS, load_public_benchmark
from reproduce import verify_bundled_data


def main() -> None:
    verify_bundled_data()
    for ds in PUBLIC_BENCHMARKS:
        sp = load_public_benchmark(ds, split_seed=5, allow_test=True)
        print(
            f"Loaded {ds:10s} | train={tuple(sp.X_train_std.shape)} | "
            f"val={tuple(sp.X_val_std.shape)} | test={tuple(sp.X_test_std.shape)} | "
            f"groups={len(sp.groups)} | B_max={sp.max_budget}"
        )


if __name__ == "__main__":
    main()
