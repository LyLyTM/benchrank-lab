"""Tests for benchrank: censuses checked against brute-force oracles."""

import itertools
import unittest
from fractions import Fraction

from benchrank.core import (
    SCORING_METHODS,
    allocation_projection,
    as_matrix,
    bootstrap_census,
    bootstrap_pair_reversal_dp,
    candidate_set,
    combined_census,
    duplicate_task,
    effective_task_weight,
    entrant_pair_changes,
    kind_mean_matrix,
    kind_weight_census,
    leaders,
    leave_one_kind_out,
    mean_scores,
    pair_diffs,
    pair_signs,
    pairs,
    resolved_pairs,
    reversal_by_resolution,
    scale_task,
    sign_flip_pvalue,
    subset_census,
    transform_scores,
    weight_grid_census,
    weighted_scores,
    within_kind_census,
)

SPECIALIST = as_matrix(
    [
        [92, 90, 68, 70, 62, 64],
        [78, 77, 76, 75, 74, 73],
        [64, 66, 94, 92, 68, 70],
        [66, 68, 68, 70, 92, 89],
        [60, 85, 60, 85, 60, 85],
    ]
)
CONSISTENT = as_matrix(
    [
        [84, 82, 85, 83, 86, 84, 82, 85],
        [81, 80, 82, 84, 83, 82, 79, 83],
        [77, 76, 78, 77, 79, 78, 76, 78],
        [68, 69, 67, 68, 70, 69, 68, 67],
        [88, 74, 88, 74, 88, 74, 88, 74],
    ]
)
KINDS = ("X", "X", "Y", "Y", "Z", "Z")


class TestBasics(unittest.TestCase):
    def test_mean_and_leader(self):
        self.assertEqual(
            mean_scores(SPECIALIST),
            (
                Fraction(223, 3),
                Fraction(151, 2),
                Fraction(227, 3),
                Fraction(151, 2),
                Fraction(145, 2),
            ),
        )
        self.assertEqual(leaders(mean_scores(SPECIALIST)), (2,))

    def test_weighted_scores_normalises(self):
        mat = as_matrix([[10, 20], [0, 30]])
        self.assertEqual(
            weighted_scores(mat, [1, 3]), (Fraction(35, 2), Fraction(45, 2))
        )
        self.assertEqual(
            weighted_scores(mat, [2, 6]), weighted_scores(mat, [1, 3])
        )

    def test_float_scores_rejected(self):
        with self.assertRaises(TypeError):
            as_matrix([[1.5, 2]])

    def test_ragged_matrix_rejected(self):
        with self.assertRaises(ValueError):
            as_matrix([[1, 2], [3]])


class TestScoringRules(unittest.TestCase):
    def test_hand_values(self):
        self.assertEqual(transform_scores(SPECIALIST, "median")[1], Fraction(151, 2))
        self.assertEqual(transform_scores(SPECIALIST, "min")[1], Fraction(73))
        self.assertEqual(transform_scores(SPECIALIST, "max")[2], Fraction(94))
        self.assertEqual(
            transform_scores(SPECIALIST, "trimmed_mean")[0], Fraction(73)
        )

    def test_balanced_model_wins_robust_rules(self):
        for method in ("median", "trimmed_mean", "min", "midrank_mean", "win_rate"):
            self.assertEqual(leaders(transform_scores(SPECIALIST, method)), (1,), method)

    def test_midrank_points_sum(self):
        # Per task the points sum to M(M+1)/2, so the means do too.
        scores = transform_scores(SPECIALIST, "midrank_mean")
        self.assertEqual(sum(scores), Fraction(5 * 6, 2))

    def test_midrank_ties_share_points(self):
        mat = as_matrix([[10], [10], [5]])
        self.assertEqual(
            transform_scores(mat, "midrank_mean"),
            (Fraction(5, 2), Fraction(5, 2), Fraction(1)),
        )

    def test_win_rate_complement(self):
        scores = transform_scores(SPECIALIST, "win_rate")
        self.assertEqual(sum(scores), Fraction(5, 2))

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            transform_scores(SPECIALIST, "geometric_mean")


class TestCensuses(unittest.TestCase):
    def test_bootstrap_matches_ordered_brute_force(self):
        mat = as_matrix([[9, 1, 4], [5, 5, 5], [2, 8, 3]])
        census = bootstrap_census(mat)
        # Brute force over all 3**3 ordered resamples.
        credit = [Fraction(0)] * 3
        reversal = {p: Fraction(0) for p in pairs(mat)}
        base_signs = pair_signs(mean_scores(mat))
        total = 0
        for draw in itertools.product(range(3), repeat=3):
            counts = [draw.count(c) for c in range(3)]
            scores = weighted_scores(mat, counts)
            lead = leaders(scores)
            for i in lead:
                credit[i] += Fraction(1, len(lead))
            signs = pair_signs(scores)
            for p in reversal:
                if base_signs[p] != 0 and signs[p] == -base_signs[p]:
                    reversal[p] += 1
            total += 1
        self.assertEqual(
            census["leader_credit"], tuple(c / total for c in credit)
        )
        self.assertEqual(
            census["pair_reversal"], {p: v / total for p, v in reversal.items()}
        )

    def test_bootstrap_credit_sums_to_one(self):
        census = bootstrap_census(SPECIALIST)
        self.assertEqual(sum(census["leader_credit"]), Fraction(1))

    def test_dp_matches_census(self):
        self.assertEqual(
            bootstrap_pair_reversal_dp(SPECIALIST),
            bootstrap_census(SPECIALIST)["pair_reversal"],
        )
        self.assertEqual(
            bootstrap_pair_reversal_dp(CONSISTENT),
            bootstrap_census(CONSISTENT)["pair_reversal"],
        )

    def test_subset_full_size_is_identity(self):
        census = subset_census(SPECIALIST, 6)
        self.assertEqual(census["expected_changed_pairs"], Fraction(0))
        self.assertEqual(census["leader_credit"][2], Fraction(1))

    def test_weight_grid_point_count(self):
        # C(d+T-1, T-1) grid points.
        self.assertEqual(weight_grid_census(SPECIALIST, 6)["grid_points"], 462)
        self.assertEqual(weight_grid_census(SPECIALIST, 2)["grid_points"], 21)

    def test_combined_interaction_is_negative_here(self):
        combined = combined_census(SPECIALIST)
        self.assertLess(combined["interaction"], 0)
        self.assertGreater(
            combined["design_changed_rate"], combined["scoring_changed_rate"]
        )

    def test_within_kind_vs_kind_mix(self):
        within = within_kind_census(SPECIALIST, KINDS)
        kindw = kind_weight_census(SPECIALIST, KINDS, 6)
        loko = leave_one_kind_out(SPECIALIST, KINDS)
        self.assertLess(
            within["expected_changed_pairs"], kindw["expected_changed_pairs"]
        )
        self.assertLess(
            within["expected_changed_pairs"], loko["expected_changed_pairs"]
        )

    def test_kind_mean_matrix(self):
        collapsed, order = kind_mean_matrix(SPECIALIST, KINDS)
        self.assertEqual(order, ("X", "Y", "Z"))
        self.assertEqual(collapsed[0], (Fraction(91), Fraction(69), Fraction(63)))


class TestResolution(unittest.TestCase):
    def test_sign_flip_floor(self):
        # All differences the same sign: only 2 of 2**T flips are extreme.
        self.assertEqual(
            sign_flip_pvalue([Fraction(1)] * 6), Fraction(2, 64)
        )
        self.assertEqual(
            sign_flip_pvalue([Fraction(3), Fraction(-3)]), Fraction(1)
        )

    def test_sign_flip_matches_brute_force(self):
        diffs = pair_diffs(SPECIALIST, 0, 1)
        observed = abs(sum(diffs))
        extreme = sum(
            1
            for signs in itertools.product((1, -1), repeat=6)
            if abs(sum(s * d for s, d in zip(signs, diffs))) >= observed
        )
        self.assertEqual(sign_flip_pvalue(diffs), Fraction(extreme, 64))

    def test_specialist_nothing_resolved(self):
        self.assertEqual(sum(resolved_pairs(SPECIALIST, Fraction(1, 5)).values()), 0)
        self.assertEqual(
            candidate_set(SPECIALIST, Fraction(1, 5)), (0, 1, 2, 3, 4)
        )

    def test_consistent_resolution_split(self):
        result = reversal_by_resolution(CONSISTENT, Fraction(1, 20))
        self.assertEqual(result["n_resolved"], 7)
        self.assertLess(
            result["resolved_reversal"], result["unresolved_reversal"] / 100
        )
        self.assertEqual(candidate_set(CONSISTENT, Fraction(1, 20)), (0, 4))


class TestDesignEdits(unittest.TestCase):
    def test_mean_immune_to_entrants(self):
        for entrant in (0, 50, 100):
            result = entrant_pair_changes(SPECIALIST, [[entrant] * 6], "mean")
            self.assertEqual(result["changed_pairs"], [])

    def test_minmax_entrant_reversals(self):
        result = entrant_pair_changes(SPECIALIST, [[50] * 6], "minmax_mean")
        self.assertEqual(len(result["changed_pairs"]), 4)
        self.assertEqual(result["leaders_before"], (2,))
        self.assertEqual(result["leaders_after"], (3,))

    def test_scale_task_flips_mean_not_midrank(self):
        scaled = scale_task(SPECIALIST, 0, 2)
        self.assertEqual(leaders(mean_scores(scaled)), (0,))
        self.assertEqual(
            leaders(transform_scores(scaled, "midrank_mean")),
            leaders(transform_scores(SPECIALIST, "midrank_mean")),
        )

    def test_duplicate_task_weight_and_leader(self):
        dup = duplicate_task(SPECIALIST, 0, 1)
        self.assertEqual(effective_task_weight(dup, 0), Fraction(2, 7))
        self.assertEqual(leaders(mean_scores(dup)), (0,))

    def test_allocation_strategies(self):
        counts, variances = (20, 4, 2), (100, 100, 100)
        prop = allocation_projection(counts, variances, 50, "proportional")
        least = allocation_projection(counts, variances, 50, "least_represented")
        greedy = allocation_projection(counts, variances, 50, "variance_greedy")
        self.assertEqual(sum(prop["counts_after"]), 76)
        self.assertEqual(least["counts_after"], (26, 25, 25))
        self.assertLess(least["variance_after"], prop["variance_after"])
        # Equal variances: greedy and least-represented coincide.
        self.assertEqual(greedy["counts_after"], least["counts_after"])

    def test_allocation_greedy_beats_least_when_variances_differ(self):
        counts, variances = (20, 4, 2), (100, 400, 25)
        least = allocation_projection(counts, variances, 50, "least_represented")
        greedy = allocation_projection(counts, variances, 50, "variance_greedy")
        self.assertLess(greedy["variance_after"], least["variance_after"])

    def test_allocation_exact_variance(self):
        proj = allocation_projection((2, 2), (8, 8), 0, "proportional")
        # sum sigma^2/n / K^2 = (4+4)/4 = 2.
        self.assertEqual(proj["variance_before"], Fraction(2))
        self.assertEqual(proj["variance_ratio"], Fraction(1))


if __name__ == "__main__":
    unittest.main()
