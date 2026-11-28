import copy
import tempfile
import unittest
from pathlib import Path

import rq3_two_read_run as subject

CIRCUIT = "draper_qft_adder_indep_qiskit_2.qasm"
# Three-qubit circuit whose stored records are recomputed and reproduced.
STORED_CIRCUIT = "bv_indep_qiskit_3.qasm"
RECORDS = subject.ROOT / "results" / "rq3_two_read"


def stored_records(name, circuit=STORED_CIRCUIT):
    """Records of one circuit in a stored record file."""
    found = []
    for record in subject.read_records(RECORDS / name):
        if record["circuit"] == circuit:
            found.append(record)
        elif found:
            break
    return found


def without_p1(records):
    """(records without p1_expected, the p1_expected values in read order)."""
    records, values = copy.deepcopy(records), []
    for record in records:
        values.extend(read.pop("p1_expected") for read in record.get("reads", []))
    return records, values


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entry = subject.read_json(subject.DATASET)["circuits"][CIRCUIT]
        cls.variants = subject.read_json(subject.MULTI_DATASET)["circuits"][CIRCUIT]["variants"]

    def test_single_fault_run_writes_one_record_per_sample(self):
        with tempfile.TemporaryDirectory() as folder:
            path, other = Path(folder) / "records.jsonl.gz", Path(folder) / "again.jsonl.gz"
            records = subject.run("single", CIRCUIT, path, shots=256)
            self.assertEqual(list(subject.read_records(path)), records)
            subject.run("single", CIRCUIT, other, shots=256)
            self.assertEqual(other.read_bytes(), path.read_bytes())
        slots = [m["slot"] for m in self.entry["mutants"]]
        self.assertEqual([r["sample"] for r in records], ["correct"] + [s["slot_id"] for s in slots])
        for record, slot in zip(records[1:], slots):
            if slot["output_equivalent"]:
                self.assertEqual(record, {"circuit": CIRCUIT, "sample": slot["slot_id"], "status": "output-equivalent"})
            else:
                self.assertEqual((record["status"], record["changed_gates"]), ("complete", [slot["gate"]]))
                self.assertNotIn("covered_faults", record)

    def test_multi_fault_run_adds_fault_coverage_and_localization(self):
        with tempfile.TemporaryDirectory() as folder:
            records = subject.run("multi", CIRCUIT, Path(folder) / "records.jsonl.gz", shots=256)
        self.assertEqual([r["sample"] for r in records], ["correct"] + [v["variant"] for v in self.variants])
        for record, variant in zip(records[1:], self.variants):
            self.assertEqual(len(record["changed_gates"]), variant["faults"])
            self.assertLessEqual(set(record["covered_faults"]), set(record["changed_gates"]))
            self.assertEqual(len(record["covered_faults"]), sum(variant["covered"]))
            self.assertIsInstance(record["loc_any"], bool)
            self.assertIsInstance(record["loc_all"], bool)

    def test_run_reproduces_the_stored_records(self):
        stored, stored_p1 = without_p1(stored_records("single_fault_records.jsonl.gz"))
        with tempfile.TemporaryDirectory() as folder:
            records, p1 = without_p1(subject.run("single", STORED_CIRCUIT, Path(folder) / "records.jsonl.gz"))
        self.assertEqual(len(records), 16)
        self.assertEqual(records, stored)
        self.assertEqual(len(p1), len(stored_p1))
        for value, expected in zip(p1, stored_p1):
            self.assertAlmostEqual(value, expected, delta=subject.P1_TOL)

    def test_variant_tags(self):
        one = {"seed": 2, "slots": ["c.qasm|s2|m0"]}
        self.assertEqual(subject.variant_tag(one, [7]), "mutant-c.qasm|s2|m0")
        three = {"seed": 5, "slots": ["c.qasm|s5|m0", "c.qasm|s5|m1", "c.qasm|s5|m2"]}
        self.assertEqual(subject.variant_tag(three, [19, 8, 11]), "s5m3g19,8,11")


class StoredRecordTests(unittest.TestCase):
    def test_stored_decisions_follow_from_stored_counts(self):
        reference = subject._Reference()
        for name in ("single_fault_records.jsonl.gz", "multi_fault_records.jsonl.gz"):
            for record in stored_records(name):
                self.assertEqual(subject.check_record(record, reference), [], record["sample"])

    def test_changed_records_are_reported(self):
        reference = subject._Reference()
        records = stored_records("multi_fault_records.jsonl.gz")
        detected = next(r for r in records if r["detected"])
        changed = copy.deepcopy(detected)
        for read in changed["reads"]:
            read["flag"] = False
        issues = subject.check_record(changed, reference)
        self.assertIn("detected", issues)
        self.assertIn("first_flagged", issues)
        changed = copy.deepcopy(detected)
        changed["batches"][0]["seed"] += 1
        self.assertEqual(subject.check_record(changed, reference), ["batches"])
        changed = copy.deepcopy(detected)
        changed["reads"].pop()
        self.assertTrue(subject.check_record(changed, reference))
        changed = copy.deepcopy(detected)
        changed["loc_all"] = not changed["loc_all"]
        self.assertEqual(subject.check_record(changed, reference), ["loc_all"])

    def test_changed_reads_are_reported(self):
        reference = subject._Reference()
        record = stored_records("single_fault_records.jsonl.gz")[0]
        changed = copy.deepcopy(record)
        read = next(r for r in changed["reads"] if r["read"] == "second" and r["count1"] == 0)
        read["shots"] //= 2
        self.assertEqual(subject.check_record(changed, reference), [f"read {read['node']} second"])
        changed = copy.deepcopy(record)
        read = next(r for r in changed["reads"] if r["read"] == "first")
        read["p1_expected"] = 0.3
        read["flag"] = bool(subject.read_flag("first", read["count1"], read["shots"], 0.3, changed["alpha_read"]))
        self.assertIn(f"read {read['node']} first", subject.check_record(changed, reference))


if __name__ == "__main__":
    unittest.main()
