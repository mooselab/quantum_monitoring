import gzip
import json
import tempfile
import unittest
from pathlib import Path

import rq4_noise_tables as subject

ROOT = Path(__file__).resolve().parents[1]
NOISE = ROOT / "results" / "rq4_noise"
SWEEP = ROOT / "results" / "rq4_small_angle"
SCALES = ("0", "0.25", "0.5", "1", "2")

# Candidate-covered detection (%) / false alarms (%): mean and sample SD of the 20 repetition rates.
DETECTION = {
    "qmon": ["98.0/0.20/0.41", "97.1/0.60/0.75", "97.1/0.90/1.25", "96.9/1.05/0.89", "96.5/1.20/0.95"],
    "statistical": ["93.2/1.20/1.20", "93.0/1.00/1.12", "92.9/1.30/1.17", "92.8/0.70/0.92", "92.8/0.75/0.79"],
    "projection": ["98.0/0.00/0.00", "97.0/0.70/0.80", "96.6/0.65/0.67", "96.1/0.75/0.64", "95.1/0.95/1.28"],
    "dynamic_ancilla": ["98.2/0.00/0.00", "95.7/1.05/1.28", "95.0/1.05/1.15", "94.2/0.75/0.85", "91.2/0.65/0.59"],
}
# All-mutant detection: mean and sample SD (%) over the five mutation seeds, pooled detections of 1,373.
ALL_MUTANTS = {
    "qmon": ["54.9/10.1/754", "54.3/10.1/745", "54.2/9.7/744", "54.1/10.5/743", "54.0/10.4/741"],
    "projection": ["54.4/10.2/747", "54.1/10.2/743", "54.1/10.3/743", "53.7/10.6/737", "53.3/11.0/731"],
    "dynamic_ancilla": ["54.5/10.1/748", "53.6/11.0/735", "53.1/10.9/728", "52.7/10.4/723", "50.9/11.2/699"],
    "statistical": ["52.4/8.6/720", "52.2/8.9/716", "51.9/9.1/712", "51.9/9.1/712", "52.0/9.5/714"],
}
# QMon-only / other-only detections among the 762 candidate-covered mutants, and the McNemar p-value.
MCNEMAR = {
    "projection": ["0/0 1", "4/3 1", "7/3 0.344", "8/2 0.109", "12/2 0.0129"],
    "dynamic_ancilla": ["0/1 1", "12/1 0.0034", "17/1 1.45e-4", "22/2 3.59e-5", "40/0 1.82e-12"],
    "statistical": ["37/0 1.46e-11", "32/1 7.92e-9", "33/1 4.07e-9", "32/1 7.92e-9", "28/0 7.45e-9"],
}
# Small-angle sweep: detected candidate-covered variants per scale in the order
# parameter 0.02, 0.05, 0.1, 0.2, 0.5 (of 28), phase 0.2, 0.5 (of 14), false alarms (of 280).
SWEEP_ROWS = {
    "qmon": ["0 24 28 28 28 12 13 0", "2 16 27 28 28 11 12 2", "3 20 26 28 28 9 12 1",
             "0 19 25 28 28 9 12 1", "0 14 25 27 28 6 12 6"],
    "projection": ["0 21 28 28 28 12 13 0", "0 0 20 28 28 12 13 1", "0 0 7 28 28 9 12 1",
                   "0 0 3 28 28 10 12 3", "1 0 0 26 28 7 12 1"],
    "dynamic_ancilla": ["0 18 28 28 28 12 13 0", "1 0 7 24 28 7 12 4", "0 0 2 23 28 6 12 0",
                        "0 0 1 18 28 5 11 2", "0 0 2 11 25 2 11 8"],
    "statistical": ["1 23 28 28 28 0 0 5", "1 19 26 28 28 0 0 3", "3 23 26 28 28 0 0 1",
                    "4 17 26 28 28 0 0 3", "2 14 24 26 28 0 0 2"],
}


class FormatTests(unittest.TestCase):
    def test_mcnemar_p(self):
        self.assertEqual(subject.mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(subject.mcnemar_p(12, 1), 28 / 8192)
        self.assertAlmostEqual(subject.mcnemar_p(1, 12), 28 / 8192)

    def test_format_p(self):
        self.assertEqual([subject.format_p(p) for p in (1.0, 0.34375, 0.012939, 0.003418, 1.4496e-4, 1.82e-12)],
                         ["1", "0.344", "0.0129", "0.0034", "1.45e-4", "1.82e-12"])


class LoadTests(unittest.TestCase):
    def test_two_records_of_one_circuit_and_scale_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            config = {"methods": ["qmon"], "scales": [0.0], "circuits": ["a.qasm", "b.qasm"]}
            (directory / "config.json").write_text(json.dumps(config))

            def write(circuits):
                with gzip.open(directory / "records_qmon.jsonl.gz", "wt") as stream:
                    for circuit in circuits:
                        stream.write(json.dumps({"circuit": circuit, "scale": 0.0, "method": "qmon"}) + "\n")

            write(["a.qasm", "b.qasm"])
            self.assertEqual(list(subject.load(directory)[1][(0.0, "qmon")]), config["circuits"])
            for circuits in (["a.qasm", "b.qasm", "a.qasm"], ["b.qasm", "a.qasm"], ["a.qasm"]):
                write(circuits)
                with self.assertRaises(ValueError):
                    subject.load(directory)


class NoiseTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = subject.noise_tables(*subject.load(NOISE))

    def test_stored_tables_follow_from_the_records(self):
        stored = json.loads((NOISE / "tables.json").read_text())
        self.assertEqual(json.loads(json.dumps(self.tables)), stored)
        self.assertEqual((NOISE / "tables.txt").read_text(), "\n".join(subject.noise_text(stored)) + "\n")

    def test_population(self):
        self.assertEqual(self.tables["population"], {
            "circuits": 100, "mutants": 1373, "candidate_covered": 762, "not_candidate_covered": 611,
            "correct_tests_per_scale": 2000, "test_shots": 8192, "calibration_shots": 32768})

    def test_candidate_covered_detection_and_false_alarms(self):
        for method, expected in DETECTION.items():
            for scale, cell in zip(SCALES, expected):
                row = self.tables["scales"][scale][method]
                alarms = row["false_alarms"]
                self.assertEqual(f"{row['candidate_covered']['percent']:.1f}/"
                                 f"{alarms['repetition_mean_percent']:.2f}/{alarms['repetition_sd_percent']:.2f}",
                                 cell, (method, scale))
                self.assertEqual((row["candidate_covered"]["total"], alarms["tests"]), (762, 2000))
        qmon = [self.tables["scales"][s]["qmon"] for s in ("0", "2")]
        self.assertEqual([q["candidate_covered"]["detected"] for q in qmon], [747, 735])
        self.assertEqual([q["false_alarms"]["flags"] for q in qmon], [4, 24])
        self.assertEqual([f"{q['false_alarms']['percent']:.1f}" for q in qmon], ["0.2", "1.2"])

    def test_all_mutant_detection(self):
        for method, expected in ALL_MUTANTS.items():
            for scale, cell in zip(SCALES, expected):
                row = self.tables["scales"][scale][method]["all"]
                self.assertEqual(f"{row['seed_mean_percent']:.1f}/{row['seed_sd_percent']:.1f}/{row['detected']}",
                                 cell, (method, scale))
                self.assertEqual((row["total"], len(row["by_seed"])), (1373, 5))

    def test_paired_comparisons(self):
        for method, expected in MCNEMAR.items():
            for scale, cell in zip(SCALES, expected):
                row = self.tables["mcnemar"][scale][method]
                self.assertEqual(f"{row['qmon_only']}/{row['other_only']} {subject.format_p(row['p'])}",
                                 cell, (method, scale))

    def test_usable_trials(self):
        for scale in SCALES:
            for method, row in self.tables["scales"][scale].items():
                usable = row["usable_trials"]
                self.assertEqual(usable["comparisons"], 31460 if method == "qmon" else 16080)
                self.assertEqual(usable["zero_calibration_trials"], 0)
                if method in ("qmon", "statistical"):
                    self.assertEqual((usable["min"], usable["max"]), (8192, 8192))
                if (scale, method) != ("2", "dynamic_ancilla"):
                    self.assertEqual(usable["zero_test_trials"], 0)
                    self.assertEqual(row["false_alarms"]["undecided"], 0)
        projection = self.tables["scales"]["2"]["projection"]["usable_trials"]
        dynamic = self.tables["scales"]["2"]["dynamic_ancilla"]["usable_trials"]
        self.assertEqual((projection["min"], projection["median"], projection["max"]), (3277, 7432, 8192))
        self.assertEqual((dynamic["min"], dynamic["median"], dynamic["max"]), (0, 6428.5, 8192))
        self.assertEqual(dynamic["zero_test_trials"], 102)


class SweepTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = subject.sweep_tables(*subject.load(SWEEP))

    def test_stored_tables_follow_from_the_records(self):
        stored = json.loads((SWEEP / "tables.json").read_text())
        self.assertEqual(json.loads(json.dumps(self.tables)), stored)
        self.assertEqual((SWEEP / "tables.txt").read_text(), "\n".join(subject.sweep_text(stored)) + "\n")

    def test_population(self):
        self.assertEqual(self.tables["population"], {
            "circuits": 14, "sites": 42, "site_gates": {"rx": 9, "ry": 33}, "variants": 504,
            "parameter_faults": 420, "phase_faults": 84,
            "candidate_covered_variants": 168, "not_candidate_covered_variants": 336,
            "candidate_covered_sites": 14, "candidate_covered_site_gates": ["ry"],
            "circuits_with_candidate_covered_sites": 7, "correct_tests_per_scale": 280})

    def test_detected_variants_and_false_alarms(self):
        faults = [("parameter", d) for d in (0.02, 0.05, 0.1, 0.2, 0.5)] + [("phase", 0.2), ("phase", 0.5)]
        for method, expected in SWEEP_ROWS.items():
            for scale, cells in zip(SCALES, expected):
                entry = self.tables["scales"][scale]
                self.assertEqual([(r["fault"], r["delta_rad"]) for r in entry["detected"]], faults)
                self.assertEqual([r["variants"] for r in entry["detected"]], [28] * 5 + [14] * 2)
                self.assertEqual(entry["false_alarms"][method]["tests"], 280)
                observed = [r[method] for r in entry["detected"]] + [entry["false_alarms"][method]["flags"]]
                self.assertEqual(" ".join(map(str, observed)), cells, (method, scale))


if __name__ == "__main__":
    unittest.main()
