import contextlib
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path

import rq4_noise_circuits
import rq4_noise_run as subject
from rq3_realexec_eval import _seed32

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "rq4_noise"
SMALL = "draper_qft_adder_indep_qiskit_2.qasm"


class ConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((RESULTS / "config.json").read_text())

    def test_run_parameters(self):
        config = self.config
        self.assertEqual(config["circuits"], rq4_noise_circuits.read_circuit_list())
        self.assertEqual(config["methods"], list(rq4_noise_circuits.METHODS))
        self.assertEqual(config["scales"], [0.0, 0.25, 0.5, 1.0, 2.0])
        self.assertEqual((config["test_shots"], config["calibration_shots"], config["correct_repeats"]),
                         (8192, 32768, 20))
        self.assertEqual((config["alpha"], config["base_seed"]), (0.01, subject.BASE_SEED))
        self.assertEqual(sum(len(v) for v in config["samples"].values()), 1373)

    def test_stored_seeds_follow_the_seed_labels(self):
        for method in self.config["methods"]:
            record = next(subject.read_records(RESULTS, method))
            label, mode = subject.SEED_LABELS[method]
            for index, unit in enumerate(record["calibration"]):
                self.assertEqual(unit["seed"], _seed32(subject.BASE_SEED, record["circuit"], record["scale"],
                                                       label, mode, "calibration", index))
            test = record["tests"][-1]
            self.assertEqual(test["executions"][0]["seed"],
                             _seed32(subject.BASE_SEED, record["circuit"], record["scale"],
                                     label, mode, test["sample"], 0))

    def test_stored_templates_cover_every_circuit_and_scale(self):
        stored = self.config["dynamic_ancilla_templates"]
        self.assertEqual(list(stored), self.config["circuits"])
        for sets in stored.values():
            self.assertEqual(sorted(s for item in sets for s in item["scales"]), self.config["scales"])
        name = next(n for n, sets in stored.items() if len(sets) == 2)
        with contextlib.redirect_stdout(io.StringIO()):
            qc, plan, _ = rq4_noise_circuits.load_circuit(name)
            circuits = []
            for item in stored[name]:
                rq4_noise_circuits.use_templates_payload(plan, item["templates"])
                (unit,) = rq4_noise_circuits.executions(qc, plan, "dynamic_ancilla")
                circuits.append(unit["circuit"])
        self.assertNotEqual(circuits[0], circuits[1])
        self.assertEqual(circuits[0].count_ops()["cx"], circuits[1].count_ops()["cx"])

    def test_record_name(self):
        self.assertEqual(subject.record_name("bv_indep_qiskit_5.qasm", 0.25, "qmon"),
                         "bv_indep_qiskit_5__s0.25__qmon.json")
        self.assertEqual(subject.record_name("bv_indep_qiskit_5.qasm", 1.0, "projection"),
                         "bv_indep_qiskit_5__s1__projection.json")


class RunTests(unittest.TestCase):
    """One 2-qubit circuit at scale 1 with 256 test shots and one correct-circuit test."""

    @classmethod
    def setUpClass(cls):
        stored = json.loads((RESULTS / "config.json").read_text())
        cls.config = dict(
            stored, circuits=[SMALL], scales=[1.0], test_shots=256, calibration_shots=512, correct_repeats=1,
            samples={SMALL: stored["samples"][SMALL]},
            second_read_unitaries={SMALL: stored["second_read_unitaries"][SMALL]},
            dynamic_ancilla_templates={SMALL: stored["dynamic_ancilla_templates"][SMALL]})
        cls.directory = tempfile.TemporaryDirectory()
        cls.records = Path(cls.directory.name) / "records"
        with contextlib.redirect_stdout(io.StringIO()):
            subject.run(cls.config, SMALL, 1.0, cls.records)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def _record(self, method):
        return json.loads((self.records / subject.record_name(SMALL, 1.0, method)).read_text())

    def test_run_rejects_other_circuits_and_scales(self):
        with self.assertRaises(ValueError):
            subject.run(self.config, "bv_indep_qiskit_3.qasm", 1.0, self.records)
        with self.assertRaises(ValueError):
            subject.run(self.config, SMALL, 3.0, self.records)

    def test_run_needs_one_template_set_for_the_scale(self):
        for sets in ([], self.config["dynamic_ancilla_templates"][SMALL] * 2):
            with self.assertRaises(ValueError):
                subject.run(dict(self.config, dynamic_ancilla_templates={SMALL: sets}), SMALL, 1.0, self.records)

    def test_run_replaces_a_record_file(self):
        path = self.records / subject.record_name(SMALL, 1.0, "projection")
        stored = path.read_text()
        path.write_text("{}\n")
        with contextlib.redirect_stdout(io.StringIO()):
            subject.run(self.config, SMALL, 1.0, self.records)
        self.assertEqual(path.read_text(), stored)

    def test_record_format(self):
        for method in self.config["methods"]:
            record = self._record(method)
            self.assertEqual(set(record), {"circuit", "scale", "method", "family_size",
                                           "executions", "calibration", "tests"})
            self.assertEqual(record["family_size"], 6 if method == "qmon" else 4)
            self.assertEqual(len(record["executions"]), 4 if method == "statistical" else 1)
            self.assertEqual("reads" in record["executions"][0], method == "qmon")
            self.assertEqual([t["sample"] for t in record["tests"]],
                             ["correct_00"] + [s["sample"] for s in self.config["samples"][SMALL]])
            for unit in record["calibration"]:
                self.assertEqual(unit["shots"], 512)
            for test in record["tests"]:
                self.assertIn(test["flag"], (True, False, None))
                for unit, execution in zip(test["executions"], record["executions"]):
                    self.assertEqual(set(unit), {"seed", "shots", "count", "trials"})
                    self.assertEqual(len(unit["count"]), len(execution["nodes"]))
                    if method in ("qmon", "statistical"):
                        self.assertEqual(unit["trials"], [256] * len(unit["count"]))
                    else:
                        self.assertEqual(unit["trials"][0], 256)
            subject.check_record(self.config, record)

    def test_aggregate_is_reproducible_and_checked(self):
        first, second = Path(self.directory.name) / "a", Path(self.directory.name) / "b"
        index = subject.aggregate(self.config, self.records, first)
        subject.aggregate(self.config, self.records, second)
        self.assertEqual(len(index["records"]), 4)
        for name in index["files"]:
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
        subject.save_json(first / "config.json", self.config)
        self.assertEqual(subject.check(first), 4 * 13)
        self.assertEqual(next(subject.read_records(first, "qmon")), self._record("qmon"))
        record = self._record("projection")
        record["tests"][0]["flag"] = not record["tests"][0]["flag"]
        with self.assertRaises(ValueError):
            subject.check_record(self.config, record)
        for part in ("calibration", "tests"):
            record = self._record("projection")
            unit = record[part][0] if part == "calibration" else record[part][0]["executions"][0]
            unit["seed"] += 1
            with self.assertRaises(ValueError):
                subject.check_record(self.config, record)
        name = "records_qmon.jsonl.gz"
        with gzip.open(first / name, "rb") as stream:
            content = stream.read()
        with gzip.open(first / name, "wb") as stream:
            stream.write(content.replace(b'"correct_00"', b'"correct_01"'))
        with self.assertRaises(ValueError):
            subject.check(first, ["qmon"])


if __name__ == "__main__":
    unittest.main()
