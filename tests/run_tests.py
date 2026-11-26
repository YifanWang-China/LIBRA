from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import libra105  # noqa: E402
import libra109  # noqa: E402
import mnar_sim108  # noqa: E402


class TestLIBRAMathematicsAndPipeline(unittest.TestCase):
    def test_theorem_1a_piecewise_quadratic_bregman_closed_form(self) -> None:
        rng = np.random.default_rng(42)
        knots = np.linspace(0.01, 0.99, 65, dtype=np.float64)
        p_ref = rng.uniform(0.05, 0.95, size=128)
        p_post = rng.uniform(0.05, 0.95, size=128)
        alpha = np.ones(64, dtype=np.float64) / 64.0

        # Closed-form Equation (11)
        q_lo = knots[:-1][None, :]
        q_hi = knots[1:][None, :]
        dq = q_hi - q_lo
        u = np.clip(p_post[:, None], q_lo, q_hi)
        v = np.clip(p_ref[:, None], q_lo, q_hi)
        closed = np.sum(alpha[None, :] * ((u - v) / dq) * (p_post[:, None] - 0.5 * (u + v)), axis=1)

        self.assertTrue(np.all(closed >= -1e-12))
        # Numerical quadrature verification on sample 0
        grid = np.linspace(p_ref[0], p_post[0], 20000)
        slope = np.mean(np.clip((grid[:, None] - q_lo) / dq, 0.0, 1.0), axis=1)
        slope_post = float(np.mean(np.clip((p_post[0] - q_lo) / dq, 0.0, 1.0)))
        # D_psi(p+ || p) = int_p^{p+} (psi'(p+) - psi'(t)) dt? Wait: int_p^{p+} (p+ - t) psi''(t) dt:
        # Integrating by parts: psi(p+) - psi(p) - psi'(p)*(p+ - p) = int_p^{p+} (psi'(t) - psi'(p)) dt!
        slope_ref = float(np.mean(np.clip((p_ref[0] - q_lo) / dq, 0.0, 1.0)))
        num_div = float(np.trapezoid(slope - slope_ref, grid))
        self.assertAlmostEqual(float(closed[0]), num_div, places=6)

    def test_theorem_1b_bregman_pythagoras_mnar_orthogonality(self) -> None:
        rng = np.random.default_rng(7)
        p_obs = np.array([0.22, 0.78])
        # Conditional samples on {M_g = 1}
        p_post_samples = rng.dirichlet([3.2, 1.8], size=500)
        p_bar = p_post_samples.mean(axis=0)

        def kl(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.sum(a * (np.log(a + 1e-15) - np.log(b + 1e-15)), axis=-1)

        lhs = float(np.mean(kl(p_post_samples, p_obs)))
        rhs = float(np.mean(kl(p_post_samples, p_bar)) + kl(p_bar, p_obs))
        self.assertAlmostEqual(lhs, rhs, places=10)

    def test_theorem_2a_trapezoidal_area_bellman_weights(self) -> None:
        rng = np.random.default_rng(11)
        k = 6
        m0 = 0.55
        increments = rng.uniform(0.01, 0.06, size=k)
        m = np.concatenate([[m0], m0 + np.cumsum(increments)])
        trap_auc = float(np.mean(0.5 * (m[:-1] + m[1:])) - m0)

        # Dynamic programming recursion Q_j = ((j-0.5)/j)*r + ((j-1)/j)*Q_{j-1}
        q_val = 0.0
        for step_idx in range(k - 1, -1, -1):
            rem = k - step_idx
            r_step = float(increments[step_idx])
            q_val = ((rem - 0.5) / rem) * r_step + ((rem - 1.0) / rem) * q_val
        self.assertAlmostEqual(trap_auc, q_val, places=12)

    def test_theorem_3_lagrangian_knapsack_duality_gap(self) -> None:
        rng = np.random.default_rng(19)
        n = 200
        utilities = rng.uniform(0.0, 1.0, size=(n, 4))
        costs = np.array([1.0, 1.0, 1.25, 1.50])
        budget_total = 1.0 * n
        pairs = []
        for i in range(n):
            for g in range(4):
                pairs.append((utilities[i, g] / costs[g], utilities[i, g], costs[g]))
        pairs.sort(key=lambda x: x[0], reverse=True)
        spent = 0.0
        alg_val = 0.0
        lp_val = 0.0
        for ratio, u, c in pairs:
            if spent + c <= budget_total:
                spent += c
                alg_val += u
                lp_val += u
            else:
                rem = max(0.0, budget_total - spent)
                lp_val += ratio * rem
                break
        c_max = float(costs.max())
        self.assertLessEqual(spent, budget_total + 1e-9)
        self.assertGreaterEqual(alg_val, (1.0 - c_max / budget_total) * lp_val - 1e-9)

    def test_synthetic_mnar_data_generator_and_imports(self) -> None:
        self.assertTrue(hasattr(libra105, "DualScaleCrossResPredictor") or hasattr(libra109, "train_libra_v11"))
        ds = mnar_sim108.make_synthetic_mnar_ehr(seed=0, alpha=3.0, n_train=120, n_val=60, n_test=60)
        self.assertIsNotNone(ds)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestLIBRAMathematicsAndPipeline)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
