import unittest

import torch

from research.experiment import (
    _allocate_stratified_counts,
    derive_student_analysis_rows,
    exact_sign_flip_pvalue,
    make_train_validation_split,
    stratified_select,
)


class ResearchUtilityTests(unittest.TestCase):
    def test_allocation_has_exact_size(self) -> None:
        labels = torch.tensor([0] * 7 + [1] * 3)
        allocation = _allocate_stratified_counts(labels, 6)
        self.assertEqual(sum(allocation.values()), 6)
        self.assertEqual(allocation, {0: 4, 1: 2})

    def test_stratified_select_is_deterministic(self) -> None:
        labels = torch.tensor([index % 3 for index in range(30)])
        candidates = list(range(30))
        first = stratified_select(labels, candidates, size=12, seed=9)
        second = stratified_select(labels, candidates, size=12, seed=9)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 12)

    def test_train_validation_split_is_disjoint_and_complete(self) -> None:
        labels = torch.tensor([index % 2 for index in range(20)])
        train, validation = make_train_validation_split(labels, 6, seed=3)
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(sorted(train + validation), list(range(20)))

    def test_exact_one_sided_sign_flip_probability(self) -> None:
        # All 5 paired effects are positive. Only one of 2^5 sign assignments is
        # at least as large as the observed mean.
        self.assertEqual(exact_sign_flip_pvalue([1, 1, 1, 1, 1]), 1 / 32)

    def test_derived_analysis_separates_cardinal_and_diagonal_shifts(self) -> None:
        row = {
            "condition": "example",
            "clean_accuracy": 0.90,
            "shifted_mean_accuracy": 0.60,
            "shift_ym2_xm2": 0.40,
            "shift_ym2_xp0": 0.70,
            "shift_ym2_xp2": 0.50,
            "shift_yp0_xm2": 0.80,
            "shift_yp0_xp2": 0.60,
            "shift_yp2_xm2": 0.30,
            "shift_yp2_xp0": 0.90,
            "shift_yp2_xp2": 0.20,
        }

        derived = derive_student_analysis_rows([row])[0]

        self.assertAlmostEqual(derived["robustness_drop"], 0.30)
        self.assertAlmostEqual(derived["cardinal_shift_accuracy"], 0.75)
        self.assertAlmostEqual(derived["diagonal_shift_accuracy"], 0.35)


if __name__ == "__main__":
    unittest.main()
