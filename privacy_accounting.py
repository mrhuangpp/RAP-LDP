"""
Privacy accounting for RAP-LDP.

Conventions (identical to DP-Forward, CCS'23, Sec. 3.4 / 5.4 and its run_glue.py):

* Released tensor per sequence: block-clipped so that its total Frobenius norm is <= C,
  plus i.i.d. Gaussian noise N(0, sigma^2 C^2) on every entry.
* Local guarantee (SeqLDP, replace-one adjacency): one release is a Gaussian mechanism with
  L2 sensitivity 2C, i.e. mu = 2 / sigma in Gaussian DP. A sequence is released once per epoch;
  the k releases compose as mu_tot = sqrt(sum_e mu_e^2) (fully adaptive GDP composition,
  Smith & Thakurta 2022).
* Labels: randomized response applied once before training (DP-Forward Theorem 2), local
  eps_label = ln(p (|Y| - 1) / (1 - p)).
* Central guarantee (shuffle model, DP-Forward convention): every released embedding is one
  composition of a Poisson-subsampled Gaussian with q = 1/N (add/remove adjacency, sensitivity C);
  the label RR adds one q-subsampled pure-DP composition per released embedding (conservative,
  the noisy labels are drawn only once).

Two noise modes:
* fixed:    sigma is calibrated once (non-adaptively) for k*N compositions and never changes, so
            the PRV accountant applies directly, exactly as for DP-Forward.
* adaptive: the controller picks sigma_t from previous outputs only. Fully adaptive composition is
            enforced with an RDP privacy filter (Feldman & Zrnic 2021) that checks the budget
            BEFORE each release.
"""

import math
from typing import Dict, List, Tuple

import numpy as np
from prv_accountant import PRVAccountant
from prv_accountant.privacy_random_variables import (
    PoissonSubsampledGaussianMechanism,
    PureDPMechanism,
)
from scipy.optimize import brentq
from scipy.stats import norm

RDP_ORDERS = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64)) + [128, 256]


def rr_keep_prob(eps_label: float, num_labels: int) -> float:
    return math.exp(eps_label) / (math.exp(eps_label) + num_labels - 1)


def subsampled_pure_dp_eps(eps: float, q: float) -> float:
    return math.log1p(q * (math.exp(eps) - 1.0))


def gdp_to_eps(mu: float, delta: float) -> float:
    """(eps, delta) of a mu-GDP mechanism (Dong, Roth & Su 2022, Cor. 2.13), solved in log space."""
    if mu <= 0:
        return 0.0

    def f(e):
        a = norm.logcdf(-e / mu + mu / 2)
        b = norm.logcdf(-e / mu - mu / 2)
        return a + math.log1p(-math.exp(e + b - a)) - math.log(delta)

    if f(0.0) <= 0:
        return 0.0
    return brentq(f, 0.0, mu * mu / 2 + 20 * mu + 50)


def central_eps_prv(sigma_counts: Dict[float, int], q: float, delta: float,
                    rr_eps: float = 0.0, rr_compositions: int = 0,
                    eps_error: float = 0.05) -> Tuple[float, float]:
    """PRV (estimate, upper bound) of heterogeneous Poisson-subsampled Gaussians (+ subsampled RR)."""
    prvs, counts = [], []
    for sigma, n in sorted(sigma_counts.items()):
        if n > 0:
            prvs.append(PoissonSubsampledGaussianMechanism(noise_multiplier=sigma, sampling_probability=q))
            counts.append(int(n))
    if rr_eps > 0 and rr_compositions > 0:
        prvs.append(PureDPMechanism(eps=subsampled_pure_dp_eps(rr_eps, q)))
        counts.append(int(rr_compositions))
    if not prvs:
        return 0.0, 0.0
    acc = PRVAccountant(prvs=prvs, max_self_compositions=counts, eps_error=eps_error, delta_error=1e-10)
    _, eps_est, eps_up = acc.compute_epsilon(delta=delta, num_self_compositions=counts)
    return float(eps_est), float(eps_up)


def pure_dp_rdp(eps: float) -> np.ndarray:
    """RDP curve of an eps-DP mechanism: min(eps, alpha * eps^2 / 2) (Bun & Steinke 2016)."""
    a = np.asarray(RDP_ORDERS)
    return np.minimum(eps, a * eps * eps / 2.0)


def rdp_eps(sigma: float, q: float, steps: int, delta: float, rr_eps: float = 0.0) -> float:
    from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent
    rdp = np.asarray(compute_rdp(q=q, noise_multiplier=sigma, steps=steps, orders=RDP_ORDERS))
    if rr_eps > 0:
        rdp = rdp + steps * pure_dp_rdp(subsampled_pure_dp_eps(rr_eps, q))
    eps, _ = get_privacy_spent(orders=RDP_ORDERS, rdp=rdp, delta=delta)
    return float(eps)


def calibrate_sigma(target_eps: float, delta: float, dataset_size: int, epochs: int,
                    rr_eps: float = 0.0, accountant: str = "prv", rel_tol: float = 1e-3) -> float:
    """Smallest constant sigma whose k*N subsampled-Gaussian (+RR) compositions stay within target_eps."""
    q = 1.0 / dataset_size
    total = dataset_size * epochs

    def eps_of(s):
        if accountant == "prv":
            return central_eps_prv({s: total}, q, delta, rr_eps, total if rr_eps > 0 else 0)[0]
        return rdp_eps(s, q, total, delta, rr_eps)

    # PRV returns a floor artifact (~eps_error scale) for very large sigma, so bracket from below
    lo, hi = 0.05, 1.0
    while eps_of(hi) > target_eps:
        lo, hi = hi, 2 * hi
    while hi - lo > rel_tol * hi:
        mid = (lo + hi) / 2
        if eps_of(mid) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


class RDPFilter:
    """RDP privacy filter for adaptively chosen sigma_t (Feldman & Zrnic, NeurIPS 2021)."""

    def __init__(self, q: float, delta: float, target_eps: float, rr_eps: float = 0.0):
        from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent
        self._compute_rdp, self._spent = compute_rdp, get_privacy_spent
        self.q, self.delta, self.target = q, delta, target_eps
        self.rdp = np.zeros(len(RDP_ORDERS))
        self.rr_step = pure_dp_rdp(subsampled_pure_dp_eps(rr_eps, q)) if rr_eps > 0 else 0.0
        self._cache = {}

    def _rdp_of(self, sigma: float, n: int):
        key = (round(sigma, 6), n)
        if key not in self._cache:
            g = self._compute_rdp(q=self.q, noise_multiplier=sigma, steps=n, orders=RDP_ORDERS)
            self._cache[key] = np.asarray(g) + n * self.rr_step
        return self._cache[key]

    def admit(self, sigma: float, n: int) -> bool:
        """Check the budget BEFORE releasing; consume it only if the release is admitted."""
        cand = self.rdp + self._rdp_of(sigma, n)
        eps, _ = self._spent(orders=RDP_ORDERS, rdp=cand, delta=self.delta)
        if eps > self.target:
            return False
        self.rdp = cand
        return True

    def spent(self) -> float:
        eps, _ = self._spent(orders=RDP_ORDERS, rdp=self.rdp, delta=self.delta)
        return float(eps)


class ReleaseLedger:
    """Records every release so that local and central guarantees can be reported separately."""

    def __init__(self, dataset_size: int, delta: float, label_eps: float = 0.0, sigma_grid: float = 1e-3):
        self.N, self.delta = dataset_size, delta
        self.q = 1.0 / dataset_size
        self.label_eps = label_eps
        self.sigma_grid = sigma_grid
        self.sigma_counts: Dict[float, int] = {}
        self.epoch_min_sigma: List[float] = []

    def start_epoch(self):
        self.epoch_min_sigma.append(float("inf"))

    def record(self, sigma: float, num_released: int):
        # Round DOWN to the grid, so the reported epsilon is an upper bound
        b = math.floor(sigma / self.sigma_grid) * self.sigma_grid
        self.sigma_counts[b] = self.sigma_counts.get(b, 0) + num_released
        self.epoch_min_sigma[-1] = min(self.epoch_min_sigma[-1], sigma)

    def released(self) -> int:
        return sum(self.sigma_counts.values())

    def central_eps(self) -> Tuple[float, float]:
        n = self.released()
        return central_eps_prv(self.sigma_counts, self.q, self.delta, self.label_eps,
                               n if self.label_eps > 0 else 0)

    def local_report(self) -> dict:
        sig = [s for s in self.epoch_min_sigma if math.isfinite(s)]
        if not sig:
            return {}
        mu_total = math.sqrt(sum((2.0 / s) ** 2 for s in sig))
        eps_seq_total = gdp_to_eps(mu_total, self.delta)
        return {
            "eps_local_seq_per_release": gdp_to_eps(2.0 / min(sig), self.delta),
            "eps_local_seq_all_epochs": eps_seq_total,
            "eps_local_label": self.label_eps,
            "eps_local_pair_all_epochs": eps_seq_total + self.label_eps,
            "mu_local_all_epochs": mu_total,
            "epoch_min_sigma": sig,
        }
