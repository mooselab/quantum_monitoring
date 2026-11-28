import json
import tempfile
import unittest
from pathlib import Path

import rq3_two_read_tables as subject
from rq3_two_read_run import write_records

# Lines of tables.txt: single-fault detection, the QMon miss analysis and detection with simultaneous faults.
EXPECTED_LINES = (
    "mutants 3,570; output-equivalent 710; non-output-equivalent 2,860; candidate-covered 2,217; "
    "deployment-covered 2,206; correct circuits 238",
    "qmon | 71.1±4.5% (2,031/2,860) | 91.4±0.8% (2,026/2,217) | 0.502±0.131 (n=2,031) | 0.8% (2/238)",
    "statistical | 67.4±4.4% (1,928/2,860) | 86.7±1.6% (1,924/2,217) | 0.494±0.126 (n=1,928) | 0.0% (0/238)",
    "projection | 71.1±4.2% (2,031/2,860) | 91.6±1.0% (2,031/2,217) | 0.500±0.130 (n=2,031) | 0.0% (0/238)",
    "dynamic_ancilla | 71.3±4.4% (2,036/2,860) | 91.9±0.8% (2,036/2,217) | 0.501±0.131 (n=2,036) | 0.0% (0/238)",
    "mqt | 59.2±6.2% (1,688/2,860) | 76.1±4.0% (1,688/2,217) | 0.476±0.122 (n=1,688) | --",
    "detected 2,031; missed 829 of 2,860; pooled 29.0%; Wilson 95% 27.4%-30.7%; seeds 28.9±4.5%",
    "† fewer than 20 mutants or fewer than five seeds with mutants",
    "family | qnn | 100/120 | 83.3% | 83.3±7.8% | 12.1%",
    "family | portfolioqaoa | 82/120 | 68.3% | 68.3±16.8% | 9.9%",
    "family | portfoliovqe | 79/120 | 65.8% | 65.8±19.2% | 9.5%",
    "family | realamprandom | 79/120 | 65.8% | 65.8±20.1% | 9.5%",
    "family | su2random | 78/120 | 65.0% | 65.0±21.4% | 9.4%",
    "family | twolocalrandom | 78/120 | 65.0% | 65.0±19.7% | 9.4%",
    "replacement | cx->rzx | 133/237 | 56.1% | 59.8±12.8%† | 16.0%",
    "replacement | cx->cp | 119/144 | 82.6% | 89.0±11.2% | 14.4%",
    "replacement | cx->cz | 104/124 | 83.9% | 82.8±14.4% | 12.5%",
    "replacement | cx->rzz | 70/108 | 64.8% | 60.6±12.8%† | 8.4%",
    "arity | 2 | 693/1,250 | 55.4% | 56.9±8.1% | 83.6%",
    "arity | 1 | 136/1,610 | 8.4% | 8.6±3.2% | 16.4%",
    "coverage | not_candidate_covered | 638/643 | 99.2% | 99.2±0.2% | 77.0%",
    "coverage | deployment_covered | 180/2,206 | 8.2% | 8.2±0.8% | 21.7%",
    "coverage | deployment_gap | 11/11 | 100.0% | 100.0±0.0%† | 1.3%",
    "qnn: 100 of 100 misses not candidate-covered",
    "portfolioqaoa: 79 of 82 misses not candidate-covered",
    "not candidate-covered and detected: 5 (5 with precision 0)",
    "detections by kind of flagged read: both 1,764; second 113; computational 154",
    "deployment-covered misses 180: affected first read with unadjusted p<0.05 in 38, p<0.01 in 13; "
    "affected second read with p<0.05 in 0; no affected mid-circuit read in 3",
    "qmon detection | 74.0±7.4% (675/913) | 81.8±5.1% (831/1,015) | 86.5±7.4% (893/1,033)",
    "statistical detection | 70.5±7.5% (643/913) | 80.1±5.3% (813/1,015) | 85.4±6.1% (881/1,033)",
    "projection detection | 73.1±6.6% (667/913) | 81.9±5.8% (832/1,015) | 86.5±7.4% (893/1,033)",
    "dynamic_ancilla detection | 73.5±7.0% (671/913) | 81.9±5.8% (832/1,015) | 86.5±7.4% (893/1,033)",
    "mqt detection | 59.4±10.7% (540/913) | 69.7±4.5% (707/1,015) | 73.9±6.5% (762/1,033)",
    "qmon any_fault_localization | 99.7±0.4% (671/673) | 100.0±0.0% (828/828) | 100.0±0.0% (893/893)",
    "qmon all_fault_localization | 99.9±0.3% (672/673) | 94.4±2.2% (632/669) | 94.8±1.4% (618/652)",
    "attempted | 1,190 | 1,190 | 1,190",
    "mqt_no_decision | 78 | 66 | 72",
    "non_output_equivalent | 964 | 1,070 | 1,092",
    "mqt_no_decision_non_output_equivalent | 51 | 55 | 59",
    "detected_without_covered_fault | 2 | 3 | 0",
    "detected_with_uncovered_fault | 2 | 162 | 241",
    "qmon false alarms 2/238",
)


class TableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = subject.build_tables()
        cls.text = subject.text_report(cls.tables)

    def test_stored_records_give_the_reported_values(self):
        lines = self.text.splitlines()
        for expected in EXPECTED_LINES:
            self.assertIn(expected, lines)

    def test_stored_tables_match_the_stored_records(self):
        self.assertEqual((subject.RESULTS / "tables.txt").read_text(encoding="utf-8"), self.text)
        stored = json.loads((subject.RESULTS / "tables.json").read_text(encoding="utf-8"))
        self.assertEqual(stored, json.loads(json.dumps(self.tables)))


class RecordFileTests(unittest.TestCase):
    def test_a_second_record_of_one_sample_is_rejected(self):
        record = {"circuit": "c.qasm", "sample": "correct", "status": "complete"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "records.jsonl.gz"
            write_records(path, [record])
            self.assertEqual(subject.load_records(path), {("c.qasm", "correct"): record})
            write_records(path, [record, record])
            with self.assertRaisesRegex(ValueError, "Two records"):
                subject.load_records(path)


class StatisticsTests(unittest.TestCase):
    def test_seed_rate_uses_the_seeds_that_have_rows(self):
        rows = [{"seed": 1, "hit": 1}, {"seed": 1, "hit": 0}, {"seed": 2, "hit": 1}]
        rate = subject.seed_rate(rows, lambda row: row["hit"])
        self.assertEqual((rate["count"], rate["n"], rate["seeds"]), (2, 3, 2))
        self.assertAlmostEqual(rate["seed_mean"], 0.75)
        self.assertAlmostEqual(rate["seed_sd"], 0.5 ** 0.5 / 2)
        self.assertEqual(subject.seed_rate(rows[:2], lambda row: row["hit"])["seed_sd"], 0.0)

    def test_wilson_interval_and_binomial_p_value(self):
        low, high = subject.wilson(829, 2860)
        self.assertAlmostEqual(low, 0.27352311419995873)
        self.assertAlmostEqual(high, 0.3067609143387671)
        self.assertEqual(subject.binom_two_sided(0, 100, 0.0), 1.0)
        self.assertEqual(subject.binom_two_sided(1, 100, 0.0), 0.0)
        self.assertEqual(subject.binom_two_sided(99, 100, 1.0), 0.0)
        self.assertAlmostEqual(subject.binom_two_sided(50, 100, 0.5), 1.0)


if __name__ == "__main__":
    unittest.main()
