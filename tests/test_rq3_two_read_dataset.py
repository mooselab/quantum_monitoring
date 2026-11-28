import copy
import tempfile
import unittest
from pathlib import Path

import rq3_detection_dataset as subject
from rq3_manifest import stable_hash
from rq3_two_read_run import DATASET, MULTI_DATASET, read_json


def _inputs():
    slots = []
    for ordinal, equivalent in enumerate((False, True)):
        slots.append({"slot_id": f"c.qasm|s1|m{ordinal}", "circuit": "c.qasm", "seed": 1, "ordinal": ordinal,
                      "gate": ordinal, "original": {"name": "h"}, "replacement": {"name": "x"},
                      "mutant_qasm_sha256": "a" * 64, "output_equivalent": equivalent, "output_l1": 0.5,
                      "source_qasm_sha256": "b" * 64})
    manifest = {"slots": slots}
    manifest["manifest_sha256"] = stable_hash(manifest)
    plan = {"circuit": "c.qasm", "source_qasm_sha256": "b" * 64}
    outcome = {"complete": True, "detected": True, "first_node": (0, 0), "loc_hit": True, "loc_precision": 1.0,
               "stats": {"n": 1}}
    methods = {name: dict(outcome) for name in subject.METHODS}
    records = []
    for slot in reversed(slots):
        records.append({"slot_id": slot["slot_id"], "circuit": "c.qasm", "seed": 1, "slot_ordinal": slot["ordinal"],
                        "mut_gate": slot["gate"], "original": slot["original"], "replacement": slot["replacement"],
                        "mutant_qasm_sha256": "a" * 64, "equivalent": slot["output_equivalent"], "output_l1": 0.5,
                        "qmon_plan": plan, "in_scope_full": True, "in_scope_qmon": not slot["output_equivalent"],
                        "methods": {} if slot["output_equivalent"] else copy.deepcopy(methods)})
    alarm = {"complete": True, "false_alarm": False, "n_flagged": 0, "status": "complete",
             "conditional_false_alarm": None, "diag": {}}
    correct = {"records": [{"circuit": "c.qasm", "qmon_plan": plan,
                            "methods": {name: dict(alarm) for name in methods}}]}
    return manifest, {"records": records}, correct


class AssembleTests(unittest.TestCase):
    def test_joins_mutation_list_plans_and_stored_outcomes(self):
        manifest, mutants, correct = _inputs()
        dataset = subject.assemble(manifest, mutants, correct, {"c.qasm": "c" * 64}, {"x": "d" * 64})
        entry = dataset["circuits"]["c.qasm"]
        self.assertEqual([m["slot"]["ordinal"] for m in entry["mutants"]], [0, 1])
        first, second = entry["mutants"]
        self.assertEqual(sorted(first["assertions"]), ["dynamic_ancilla", "mqt", "projection", "statistical"])
        self.assertEqual(first["assertions"]["projection"], {
            "complete": True, "detected": True, "first_node": (0, 0), "loc_hit": True, "loc_precision": 1.0})
        self.assertEqual((first["candidate_covered"], first["deployment_covered"]), (True, True))
        self.assertEqual((second["assertions"], second["deployment_covered"]), ({}, False))
        self.assertEqual(entry["correct"]["assertions"]["statistical"], {
            "complete": True, "false_alarm": False, "n_flagged": 0, "status": "complete",
            "conditional_false_alarm": None})
        self.assertEqual(dataset["schema"], subject.SCHEMA)

    def test_rejects_a_mutation_that_differs_from_the_list(self):
        manifest, mutants, correct = _inputs()
        mutants["records"][0]["mut_gate"] = 9
        with self.assertRaisesRegex(ValueError, "differs from the mutation list"):
            subject.assemble(manifest, mutants, correct, {"c.qasm": "c" * 64}, {})

    def test_rejects_an_incomplete_stored_outcome(self):
        manifest, mutants, correct = _inputs()
        mutants["records"][1]["methods"]["mqt"]["complete"] = False
        with self.assertRaisesRegex(ValueError, "Incomplete stored outcome"):
            subject.assemble(manifest, mutants, correct, {"c.qasm": "c" * 64}, {})


class WriteTests(unittest.TestCase):
    def test_written_bytes_do_not_depend_on_the_file_name(self):
        dataset = {"schema": subject.SCHEMA, "circuits": {}}
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "a.json.gz", Path(folder) / "b.json.gz"
            subject.write_dataset(dataset, first)
            subject.write_dataset(dataset, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(read_json(first), dataset)


class StoredDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.single = read_json(DATASET)
        cls.multi = read_json(MULTI_DATASET)

    def test_single_fault_population(self):
        mutants = [m for entry in self.single["circuits"].values() for m in entry["mutants"]]
        changed = [m for m in mutants if not m["slot"]["output_equivalent"]]
        self.assertEqual((len(self.single["circuits"]), len(mutants), len(changed)), (238, 3570, 2860))
        self.assertEqual(sum(m["candidate_covered"] for m in changed), 2217)
        self.assertEqual(sum(m["deployment_covered"] for m in changed), 2206)
        self.assertEqual(self.single["schema"], subject.SCHEMA)

    def test_multi_fault_variants_are_prefixes_of_the_mutants_of_one_seed(self):
        self.assertEqual(self.multi["manifest_sha256"], self.single["manifest_sha256"])
        self.assertEqual(set(self.multi["circuits"]), set(self.single["circuits"]))
        variants = 0
        for circuit, entry in self.multi["circuits"].items():
            self.assertEqual(entry["plan_sha256"], self.single["circuits"][circuit]["plan"]["plan_sha256"])
            for variant in entry["variants"]:
                variants += 1
                expected = [f"{circuit}|s{variant['seed']}|m{k}" for k in range(variant["faults"])]
                self.assertEqual(variant["slots"], expected)
                self.assertEqual(variant["variant"], f"{circuit}|s{variant['seed']}|multi-m{variant['faults']}")
                self.assertEqual(len(variant["covered"]), variant["faults"])
                self.assertEqual(sorted(variant["assertions"]),
                                 ["dynamic_ancilla", "mqt", "projection", "statistical"])
        self.assertEqual(variants, 3570)


if __name__ == "__main__":
    unittest.main()
