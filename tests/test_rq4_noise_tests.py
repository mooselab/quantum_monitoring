import unittest

import rq4_noise_tests as subject


class ReadCountTests(unittest.TestCase):
    def test_counts_follow_the_bit_order(self):
        # Keys show bit 2, bit 1, bit 0; a space separates registers.
        counts = {"0 00": 5, "0 01": 3, "1 10": 2, "1 11": 1}
        observed = subject.read_counts(counts, 3, [0, 2, 1], 11)
        self.assertEqual(observed["count1"], [4, 3, 3])
        self.assertEqual(observed["at_risk"], [11, 7, 5])
        self.assertEqual(observed["first_failures"], [4, 2, 0])

    def test_invalid_counts_are_rejected(self):
        with self.assertRaises(ValueError):
            subject.read_counts({"00": 3}, 2, [0], 4)
        with self.assertRaises(ValueError):
            subject.read_counts({"0": 4}, 2, [0], 4)
        with self.assertRaises(ValueError):
            subject.read_counts({"00": 4}, 2, [0, 0], 4)

    def test_tested_counts(self):
        observed = {"count1": [4, 3], "at_risk": [11, 7], "first_failures": [4, 2]}
        for method in ("qmon", "statistical"):
            self.assertEqual(subject.tested_counts(method, observed, 11), ([4, 3], [11, 11]))
        for method in ("projection", "dynamic_ancilla"):
            self.assertEqual(subject.tested_counts(method, observed, 11), ([4, 2], [11, 7]))


class DecisionTests(unittest.TestCase):
    def test_fisher_alternatives(self):
        two_sided = subject.fisher_pvalue(100, 1000, 10, 250)
        self.assertLess(two_sided, 0.01)
        self.assertAlmostEqual(subject.fisher_pvalue(100, 1000, 10, 250, "greater"), 1.0, places=2)
        self.assertLess(subject.fisher_pvalue(100, 1000, 60, 250, "greater"), 1e-6)
        self.assertEqual(subject.fisher_pvalue(0, 1000, 0, 250), 1.0)
        with self.assertRaises(ValueError):
            subject.fisher_pvalue(0, 0, 1, 2)

    def test_any_flag(self):
        self.assertIs(subject.any_flag([False, None, True]), True)
        self.assertIsNone(subject.any_flag([False, None]))
        self.assertIsNone(subject.any_flag([]))
        self.assertIs(subject.any_flag([False, False]), False)

    def test_assertions_test_for_more_failures(self):
        calibration = [{"count": [100], "trials": [1000]}]
        fewer = [{"count": [5], "trials": [250]}]
        self.assertIs(subject.sample_flag("projection", calibration, fewer, 1), False)
        self.assertIs(subject.sample_flag("qmon", calibration, fewer, 1), True)

    def test_threshold_is_alpha_over_family_size(self):
        calibration = [{"count": [400, 400], "trials": [1000, 1000]}]
        test = [{"count": [130, 100], "trials": [250, 250]}]
        pvalue = subject.read_pvalues("statistical", calibration[0], test[0])[0]
        self.assertTrue(subject.ALPHA / 40 < pvalue < subject.ALPHA / 2)
        self.assertIs(subject.sample_flag("statistical", calibration, test, 2), True)
        self.assertIs(subject.sample_flag("statistical", calibration, test, 2, alpha=pvalue), False)
        wide = [{"count": [400, 400] + [0] * 38, "trials": [1000] * 40}]
        wide_test = [{"count": [130, 100] + [0] * 38, "trials": [250] * 40}]
        self.assertIs(subject.sample_flag("statistical", wide, wide_test, 40), False)
        with self.assertRaises(ValueError):
            subject.sample_flag("statistical", calibration, test, 3)

    def test_read_without_trials_gives_no_flag(self):
        calibration = [{"count": [10, 10], "trials": [1000, 990]}]
        empty = [{"count": [250, 0], "trials": [250, 0]}]
        self.assertEqual(subject.read_pvalues("dynamic_ancilla", calibration[0], empty[0])[1], None)
        self.assertIs(subject.sample_flag("dynamic_ancilla", calibration, empty, 2), True)
        quiet = [{"count": [3, 0], "trials": [250, 0]}]
        self.assertIsNone(subject.sample_flag("dynamic_ancilla", calibration, quiet, 2))


if __name__ == "__main__":
    unittest.main()
