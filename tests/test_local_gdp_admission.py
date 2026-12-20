"""CPU-only tests for the pre-release per-record GDP guard."""

import json
import math
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fractions import Fraction


class LocalGDPAdmissionTests(unittest.TestCase):
    def setUp(self):
        try:
            from local_gdp_admission import LocalGDPAdmission
        except ModuleNotFoundError as exc:
            if exc.name != 'local_gdp_admission':
                raise
            self.fail('LocalGDPAdmission module has not been implemented')
        self.guard_class = LocalGDPAdmission

    def test_three_round_forced_projection_preserves_future_rounds(self):
        sigma_ref = 2.0
        guard = self.guard_class(1, 3, sigma_ref)
        budget = Fraction(3)
        reserve = Fraction(100, 169)
        spent = Fraction(0)
        for remaining in (2, 1, 0):
            # Even the first proposal fits the gross budget, but not the
            # budget net of its two reserved future uses.
            proposed = 1.25 if remaining == 2 else 1e-100
            self.assertGreaterEqual(budget, _cost(1.25))
            sigma = guard.admit([0], proposed)
            self.assertGreater(sigma, proposed)
            self.assertLessEqual(spent + _cost(sigma) + remaining * reserve, budget)
            self.assertGreater(
                spent + _cost(math.nextafter(sigma, 0.0)) + remaining * reserve,
                budget,
            )
            spent += _cost(sigma)
        report = guard.report()
        self.assertEqual(report['max_spend_mu2'], float(spent))
        self.assertEqual(report['projected_batches'], 3)
        self.assertEqual(report['total_releases'], 3)

    def test_mixed_balance_batch_uses_tightest_record_and_common_charge(self):
        guard = self.guard_class(3, 3, 2.0)
        high_spend = guard.admit([0], 0.25)
        self.assertEqual(guard.admit([1], 4.0), 4.0)
        applied = guard.admit([1, 0], 2.0)
        self.assertGreater(applied, 2.0)
        remaining = Fraction(100, 169)
        self.assertLessEqual(_cost(high_spend) + _cost(applied) + remaining, 3)
        self.assertGreater(
            _cost(high_spend) + _cost(math.nextafter(applied, 0.0)) + remaining, 3
        )
        report = guard.report()
        self.assertEqual(report['max_spend_mu2'], float(_cost(high_spend) + _cost(applied)))
        self.assertEqual(report['sum_spend_mu2'], float(_cost(high_spend) + _cost(4.0) + 2 * _cost(applied)))
        self.assertEqual(report['release_count_histogram'], {'0': 1, '2': 2})

    def test_fixed_reference_full_schedule_never_projects(self):
        for sigma_ref in (0.3, 2.0, 3.7, 1e150):
            with self.subTest(sigma_ref=sigma_ref):
                n, epochs = 5, 3
                guard = self.guard_class(n, epochs, sigma_ref)
                for _ in range(epochs):
                    self.assertEqual(guard.admit(iter([3, 1]), sigma_ref), sigma_ref)
                    self.assertEqual(guard.admit([4, 2, 0], sigma_ref), sigma_ref)
                report = guard.report()
                self.assertEqual(report['admitted_batches'], 6)
                self.assertEqual(report['projected_batches'], 0)
                self.assertEqual(report['total_releases'], n * epochs)
                self.assertEqual(report['budget_mu2'], float(epochs * _cost(sigma_ref)))
                self.assertEqual(report['max_spend_mu2'], report['budget_mu2'])
                self.assertEqual(report['sum_spend_mu2'], float(n * epochs * _cost(sigma_ref)))
                self.assertEqual(report['reserve_mu2_per_release'], float(_cost(sigma_ref) * Fraction(100, 169)))
                self.assertEqual(report['release_count_histogram'], {'3': n})

    def test_m_plus_one_rejects_before_release_and_charges_no_other_id(self):
        guard = self.guard_class(2, 3, 2.0)
        released = []

        def release(ids, proposal):
            applied = guard.admit(ids, proposal)
            released.append(applied)

        for _ in range(3):
            release([0], 2.0)
        before = guard.report()
        with self.assertRaises(ValueError):
            release([1, 0], 2.0)
        self.assertEqual(len(released), 3)
        self.assertEqual(guard.report(), before)
        for _ in range(3):
            release([1], 2.0)
        self.assertEqual(guard.report()['release_count_histogram'], {'3': 2})

    def test_rejects_duplicate_or_invalid_ids_atomically(self):
        guard = self.guard_class(3, 3, 2.0)
        before = guard.report()
        for ids in ([], [1, 0, 1], [1, -1], [1, 3], [1, 2.0], [1, True],
                    [1, float('nan')], [1, '2'], [1, [2]], '01', None, 0):
            with self.subTest(ids=ids):
                with self.assertRaises(ValueError):
                    guard.admit(ids, 2.0)
                self.assertEqual(guard.report(), before)
        self.assertEqual(guard.admit([0, 1, 2], 2.0), 2.0)

    def test_invalid_proposal_is_rejected_atomically(self):
        guard = self.guard_class(2, 3, 2.0)
        guard.admit([0], 2.0)
        before = guard.report()
        for proposal in (True, 0, -0.0, -1, math.inf, -math.inf, math.nan,
                         '2.0', None, 10**500):
            with self.subTest(proposal=proposal):
                with self.assertRaises(ValueError):
                    guard.admit([0, 1], proposal)
                self.assertEqual(guard.report(), before)

    def test_invalid_or_unreportable_constructor_inputs_are_rejected(self):
        for args in ((0, 3, 2), (-1, 3, 2), (True, 3, 2), (1.0, 3, 2),
                     (1, 0, 2), (1, -1, 2), (1, 3.0, 2), (1, True, 2),
                     (1, 3, 0), (1, 3, -1), (1, 3, math.inf), (1, 3, math.nan),
                     (1, 3, '2'), (1, 3, True), (1, 3, 5e-324),
                     (1, 3, sys.float_info.max), (10, 3, 5e-154)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    self.guard_class(*args)

    def test_report_is_strict_json_with_only_aggregate_record_metrics(self):
        guard = self.guard_class(100, 3, 2.0)
        for _ in range(2):
            guard.admit([42], 2.0)
        guard.admit(range(90, 100), 2.0)
        report = guard.report()
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(report['release_count_histogram'], {'0': 89, '1': 10, '2': 1})
        self.assertEqual(report['spend_mu2_quantiles'], {'min': 0.0, 'p50': 0.0, 'p95': 1.0, 'p99': 1.0})
        self.assertEqual(report['max_spend_mu2'], 2.0)
        self.assertEqual(report['sum_spend_mu2'], 12.0)
        self.assertEqual(report['total_releases'], 12)
        self.assertNotIn('42', json.dumps(report))
        report['release_count_histogram']['0'] = 1000
        self.assertEqual(guard.report()['release_count_histogram']['0'], 89)

    def test_spent_fraction_is_population_mean_relative_to_per_record_cap(self):
        guard = self.guard_class(3, 3, 2.0)
        self.assertEqual(guard.spent_fraction(), 0.0)
        guard.admit([0, 1], 2.0)
        self.assertEqual(guard.spent_fraction(), 2 / 9)
        with self.assertRaises(ValueError):
            guard.admit([0, 1, 1], 1.0)
        self.assertEqual(guard.spent_fraction(), 2 / 9)
        guard.admit([2], 2.0)
        guard.admit([0, 1, 2], 2.0)
        guard.admit([0, 1, 2], 2.0)
        self.assertEqual(guard.spent_fraction(), 1.0)

    def test_report_preserves_small_spend_relative_to_cap(self):
        for sigma_ref, proposal in ((2.0, 1e20), (2.0, 1e160), (1e150, 1e165)):
            with self.subTest(sigma_ref=sigma_ref, proposal=proposal):
                guard = self.guard_class(1, 3, sigma_ref)
                guard.admit([0], proposal)
                self.assertEqual(guard.report()['sum_spend_mu2'], float(_cost(proposal)))
                self.assertEqual(guard.spent_fraction(), float(_cost(proposal) / (3 * _cost(sigma_ref))))

    def test_one_ulp_overspend_is_projected_without_tolerance(self):
        guard = self.guard_class(1, 3, 3.7)
        for _ in range(2):
            self.assertEqual(guard.admit([0], 3.7), 3.7)
        self.assertEqual(guard.admit([0], math.nextafter(3.7, 0.0)), 3.7)
        self.assertEqual(guard.report()['projected_batches'], 1)

    def test_extreme_finite_proposals_remain_strictly_accounted(self):
        guard = self.guard_class(1, 2, 2.0)
        high_sigma = sys.float_info.max
        self.assertEqual(guard.admit([0], high_sigma), high_sigma)
        # These releases spend > 0 even though their spend rounds to 0 as
        # a float. Tiny positive spend must still affect exact boundaries.
        guard = self.guard_class(1, 5, 2.0)
        for _ in range(4):
            self.assertEqual(guard.admit([0], high_sigma), high_sigma)
        # The exact floor lies strictly above the float directly below it.
        applied = guard.admit([0], 5e-324)
        spent = 4 * _cost(high_sigma)
        self.assertLessEqual(spent + _cost(applied), 5)
        self.assertGreater(spent + _cost(math.nextafter(applied, 0.0)), 5)
        # A boundary with an exactly representable mathematical floor.
        guard = self.guard_class(1, 4, 2.0)
        for _ in range(3):
            self.assertEqual(guard.admit([0], high_sigma), high_sigma)
        self.assertEqual(guard.admit([0], 1.0), math.nextafter(1.0, math.inf))


def _cost(sigma):
    return (2 / Fraction(sigma)) ** 2


if __name__ == '__main__':
    unittest.main()
