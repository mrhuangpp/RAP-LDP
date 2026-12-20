"""Pre-release accounting for per-record Gaussian GDP at sensitivity 2.

IDs must be public schedule indices in ``[0, n)``. Proposals (fixed, preset,
or learned) may depend only on public information and previous releases,
never on unreleased private inputs. Call ``admit`` before releasing anything
for a batch, and use the returned sigma for every record in it (never round
it down at the point of use).
"""

import math
from collections import Counter
from fractions import Fraction
from numbers import Integral, Real
from threading import Lock
from typing import Iterable


_RESERVE_RATIO = Fraction(100, 169)  # (1/1.30)**2 with exact decimal 1.30
# The square charge for the largest finite float is still > 2**-2048.
# Fixed-point rounding at 2**-2112 absolute units preserves tiny charges
# without accumulating an unbounded denominator across adaptive batches.
_SUM_SCALE = 1 << 2112


def _positive_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _positive_sigma(value) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError('sigma must be a finite positive real number')
    try:
        sigma = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError('sigma must be a finite positive real number') from exc
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError('sigma must be a finite positive real number')
    return sigma


def _spend(sigma: float) -> Fraction:
    return (2 / Fraction(sigma)) ** 2


def _sigma_floor(allowance: Fraction) -> float:
    """Return the smallest float whose *exact* charge fits allowance."""
    target = 4 / allowance
    # Scale the square into a normal-range float before estimating its root.
    exponent = (target.numerator.bit_length() - target.denominator.bit_length()) // 2
    scaled = target * (Fraction(2) ** (-2 * exponent))
    sigma = math.ldexp(math.sqrt(float(scaled)), exponent)
    while _spend(sigma) > allowance:
        sigma = math.nextafter(sigma, math.inf)
    lower = math.nextafter(sigma, 0.0)
    while lower > 0.0 and _spend(lower) <= allowance:
        sigma = lower
        lower = math.nextafter(sigma, 0.0)
    return sigma


class LocalGDPAdmission:
    """Cap each record at ``epochs * (2/sigma_ref)**2`` and ``epochs`` uses.

    The exact budget invariant includes a reserve for every future scheduled
    use at sigma ``1.30 * sigma_ref``. An admission both approves and charges
    its batch; a rejected admission leaves all budget and counters unchanged.
    """

    def __init__(self, n: int, epochs: int, sigma_ref: float):
        self._n = _positive_integer(n, 'n')
        self._epochs = _positive_integer(epochs, 'epochs')
        ref_cost = _spend(_positive_sigma(sigma_ref))
        self._budget = self._epochs * ref_cost
        self._reserve = ref_cost * _RESERVE_RATIO
        self._total_budget = self._n * self._budget
        try:
            representable = float(self._reserve) > 0 and math.isfinite(float(self._total_budget))
        except OverflowError:
            representable = False
        if not representable:
            raise ValueError('reference schedule is outside the reportable mu^2 range')

        self._ledger = [(Fraction(0), 0)] * self._n
        self._sum_units = 0
        self._total_releases = 0
        self._admitted_batches = 0
        self._projected_batches = 0
        self._lock = Lock()

    def admit(self, ids: Iterable[int], proposed_sigma: float) -> float:
        """Return the common applied sigma or reject the entire batch."""
        proposed = _positive_sigma(proposed_sigma)
        batch = set()
        try:
            for idx in ids:
                if isinstance(idx, bool) or not isinstance(idx, Integral):
                    raise ValueError('record IDs must be integers in range')
                idx = int(idx)
                if not 0 <= idx < self._n:
                    raise ValueError('record IDs must be integers in range')
                if idx in batch:
                    raise ValueError('duplicate record ID in batch')
                batch.add(idx)
        except TypeError as exc:
            raise ValueError('ids must be an iterable of record indices') from exc
        if not batch:
            raise ValueError('batch must not be empty')

        with self._lock:
            # Records with the same history often share a ledger tuple. Work
            # once per distinct tuple within this batch, without hashing spend.
            groups = {}
            for idx in batch:
                state = self._ledger[idx]
                if state[1] >= self._epochs:
                    raise ValueError('record release limit exhausted')
                groups.setdefault(id(state), (state, []))[1].append(idx)
            allowance = min(
                self._budget - spent - (self._epochs - count - 1) * self._reserve
                for (spent, count), _ in groups.values()
            )
            if allowance <= 0:
                raise ValueError('record privacy budget exhausted')
            applied = proposed
            charge = _spend(proposed)
            if charge > allowance:
                applied = _sigma_floor(allowance)
                charge = _spend(applied)

            # Reporting uses a bounded-size aggregate; the admission rule
            # and per-record ledger above do not use this approximation.
            units = round(len(batch) * charge * _SUM_SCALE)
            for (spent, count), group in groups.values():
                new_state = (spent + charge, count + 1)
                for idx in group:
                    self._ledger[idx] = new_state
            self._sum_units += units
            self._total_releases += len(batch)
            self._admitted_batches += 1
            self._projected_batches += int(applied > proposed)
            return applied

    def spent_fraction(self) -> float:
        """Return the population's mean spend divided by the per-record cap."""
        with self._lock:
            return float(min(Fraction(self._sum_units, _SUM_SCALE) / self._total_budget, 1))

    def report(self) -> dict:
        """Return aggregate metrics only; quantiles use the nearest rank."""
        with self._lock:
            spend = sorted(state[0] for state in self._ledger)
            histogram = Counter(state[1] for state in self._ledger)
            sum_spend = min(Fraction(self._sum_units, _SUM_SCALE), self._total_budget)
            return {
                'budget_mu2': float(self._budget),
                'reserve_mu2_per_release': float(self._reserve),
                'max_spend_mu2': float(spend[-1]),
                'sum_spend_mu2': float(sum_spend),
                'spend_mu2_quantiles': {
                    'min': float(spend[0]),
                    **{f'p{p}': float(spend[(p * self._n + 99) // 100 - 1]) for p in (50, 95, 99)},
                },
                'release_count_histogram': {str(k): v for k, v in sorted(histogram.items())},
                'total_releases': self._total_releases,
                'admitted_batches': self._admitted_batches,
                'projected_batches': self._projected_batches,
            }
