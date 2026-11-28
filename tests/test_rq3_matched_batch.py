import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from rq3_manifest import apply_replacement, circuit_qasm_sha256, operation_signature, stable_hash
from rq3_matched_batch import (
    ALPHA, METHODS, RESULTS, MatchedPlan, aggregate, assertion_template, build_batch,
    checked_plan, checkpoint_counts, count_summary, format_tables, localization, merge,
    read_dataset, read_records, run_circuit, run_method, statistical_flag,
)

SHOTS = 512


def simple_plan(circuit, batches):
    """Plan with the given batches and the expected states of a one-qubit circuit."""
    nodes = sorted(nd for batch in batches for nd in batch)
    amplitudes = {}
    state = Statevector.from_int(0, 2 ** circuit.num_qubits)
    for i, instruction in enumerate(circuit.data):
        if instruction.operation.name == "measure":
            continue
        state = state.evolve(instruction.operation,
                             [circuit.find_bit(q).index for q in instruction.qubits])
        for nd in nodes:
            if nd[0] == i:
                amplitudes[nd] = np.asarray(state.data)
    p1 = {nd: float(abs(amplitudes[nd][1]) ** 2) for nd in nodes}
    return SimpleNamespace(
        batches=batches, nodes=nodes, p1=p1, saved={"circuit": "test.qasm"},
        template=lambda method, node: assertion_template(method, amplitudes[node], p1[node]),
    )


def three_hadamards():
    """One-qubit circuit h, h, h, measure with a plan that deploys gate 0 and the final readout."""
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.h(0)
    qc.h(0)
    qc.measure(0, 0)
    saved = {
        "circuit": "test.qasm", "qmax": 24, "original_qubits": 1,
        "source_qasm_sha256": circuit_qasm_sha256(qc),
        "batches": [{"batch": 0, "nodes": [0], "cost": 0}],
        "monitor_groups": [{"gate_index": 0, "qubits": [0]}],
        "infeasible_nodes": [1], "individually_infeasible_checkpoint_nodes": [[1, 0]],
        "deployed_checkpoint_count": 2, "deployed_final_read_count": 1,
        "all_monitorable_checkpoint_count": 3,
    }
    saved["plan_sha256"] = stable_hash(saved)
    return qc, saved


class MechanismTests(unittest.TestCase):
    def setUp(self):
        self.backend = AerSimulator(method="statevector", max_parallel_threads=1,
                                    max_parallel_shots=1, shot_branching_enable=True)

    def test_statistical_measurement_changes_later_checkpoints(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.h(0)
        plan = simple_plan(qc, [[(0, 0), (1, 0)]])
        answers = {m: run_method(qc, plan, m, "correct", self.backend, SHOTS) for m in METHODS}
        self.assertTrue(answers["statistical"]["detected"])
        self.assertFalse(answers["projection"]["detected"])
        self.assertFalse(answers["dynamic_ancilla"]["detected"])
        for answer in answers.values():
            self.assertEqual(len(answer["batches"]), 1)

    def test_checkpoints_of_a_batch_are_read_in_the_same_shot(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.id(0)
        plan = simple_plan(qc, [[(0, 0), (1, 0)]])
        batch = build_batch(qc, plan, "statistical", 0)
        counts = self.backend.run(transpile(batch, self.backend), shots=SHOTS,
                                  seed_simulator=4).result().get_counts()
        self.assertEqual(set(counts), {"00", "11"})

    def test_dynamic_ancilla_is_reset_after_each_assertion(self):
        qc = QuantumCircuit(1)
        for _ in range(5):
            qc.h(0)
        plan = simple_plan(qc, [[(i, 0) for i in range(5)]])
        batch = build_batch(qc, plan, "dynamic_ancilla", 0)
        self.assertEqual(batch.num_qubits, 2)
        self.assertEqual(batch.count_ops()["reset"], 5)
        self.assertEqual(batch.count_ops()["measure"], 5)
        answer = run_method(qc, plan, "dynamic_ancilla", "correct", self.backend, SHOTS)
        self.assertEqual(answer["peak_extra_qubits"], 1)

    def test_projection_uses_no_extra_qubit(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        plan = simple_plan(qc, [[(0, 0)]])
        self.assertEqual(build_batch(qc, plan, "projection", 0).num_qubits, 1)

    def test_complex_expected_state_and_orthogonal_mutant(self):
        original = QuantumCircuit(1)
        original.ry(2 * np.arctan2(.8, .6), 0)
        original.s(0)
        plan = simple_plan(original, [[(1, 0)]])
        mutant = QuantumCircuit(1)
        mutant.ry(2 * np.arctan2(.6, .8), 0)
        mutant.sdg(0)
        for method in METHODS[1:]:
            good = run_method(original, plan, method, "good", self.backend, SHOTS)
            bad = run_method(mutant, plan, method, "bad", self.backend, SHOTS)
            self.assertFalse(good["detected"])
            self.assertEqual(bad["batches"][0]["count1"], [SHOTS])

    def test_every_batch_is_executed(self):
        qc = QuantumCircuit(1)
        qc.id(0)
        qc.id(0)
        plan = simple_plan(qc, [[(0, 0)], [(1, 0)]])
        mutant = QuantumCircuit(1)
        mutant.x(0)
        mutant.id(0)
        answer = run_method(mutant, plan, "projection", "bad", self.backend, 64)
        self.assertEqual(answer["flagged_nodes"], [[0, 0], [1, 0]])
        self.assertEqual([b["count1"] for b in answer["batches"]], [[64], [64]])
        self.assertNotEqual(answer["batches"][0]["seed"], answer["batches"][1]["seed"])

    def test_bit_order(self):
        self.assertEqual(checkpoint_counts({"001": 3, "110": 7}, 3, 10), [3, 7, 7])
        with self.assertRaises(ValueError):
            checkpoint_counts({"0": 2}, 1, 3)

    def test_threshold_is_strict(self):
        with patch("rq3_matched_batch.chisquare", return_value=SimpleNamespace(pvalue=ALPHA / 100)):
            self.assertFalse(statistical_flag(500, .5, 100, 1000))
        with patch("rq3_matched_batch.chisquare", return_value=SimpleNamespace(pvalue=ALPHA / 101)):
            self.assertTrue(statistical_flag(500, .5, 100, 1000))

    def test_deterministic_expectation(self):
        self.assertFalse(statistical_flag(0, 0, 100))
        self.assertTrue(statistical_flag(1, 0, 100))
        self.assertFalse(statistical_flag(8192, 1, 100))
        self.assertTrue(statistical_flag(8191, 1, 100))

    def test_exact_binomial_test_for_small_expected_counts(self):
        with patch("rq3_matched_batch.binomtest", return_value=SimpleNamespace(pvalue=.5)) as test:
            self.assertFalse(statistical_flag(0, .0001, 10))
            test.assert_called_once()

    def test_final_readout_in_first_batch_and_excluded_checkpoint_absent(self):
        qc, saved = three_hadamards()
        plan = MatchedPlan(qc, saved)
        self.assertEqual(plan.batches, [[(0, 0), (2, 0)]])
        for method in METHODS:
            self.assertEqual(build_batch(qc, plan, method, 0).count_ops()["measure"], 2)

    def test_changed_plan_is_rejected(self):
        _, saved = three_hadamards()
        saved["batches"][0]["cost"] = 1
        with self.assertRaisesRegex(ValueError, "checksum"):
            checked_plan(saved)

    def test_plan_batch_above_qmax_is_rejected(self):
        _, saved = three_hadamards()
        saved["batches"][0]["cost"] = 24
        saved["plan_sha256"] = stable_hash({k: v for k, v in saved.items() if k != "plan_sha256"})
        with self.assertRaisesRegex(ValueError, "exceeds Qmax"):
            checked_plan(saved)

    def test_batch_circuit_above_qmax_is_rejected(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        plan = SimpleNamespace(batches=[[(0, 0)]])
        with patch("rq3_matched_batch.QMAX", 2), self.assertRaisesRegex(ValueError, "Qmax"):
            build_batch(qc, plan, "dynamic_ancilla", 0)

    def test_localization(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.x(1)
        qc.cx(0, 1)
        self.assertEqual(localization(qc, [[2, 1], [2, 0]], 1),
                         {"first_flagged": [2, 1], "loc_hit": True, "loc_precision": 1 / 3})
        self.assertEqual(localization(qc, [[0, 0]], 1),
                         {"first_flagged": [0, 0], "loc_hit": False, "loc_precision": 0.0})
        self.assertEqual(localization(qc, [], 1),
                         {"first_flagged": None, "loc_hit": False, "loc_precision": 0.0})

    def test_nearest_rank(self):
        self.assertEqual(count_summary([1, 2, 3, 100])["p75_nearest_rank"], 3)


class RunTests(unittest.TestCase):
    def test_run_writes_one_record_per_sample(self):
        qc, saved = three_hadamards()
        replacement = {"name": "x", "qubits": [0], "params": []}
        slot = {
            "slot_id": "test.qasm|s1|m0", "seed": 1, "gate": 0, "output_equivalent": False,
            "original": operation_signature(qc, 0), "replacement": replacement,
            "source_qasm_sha256": circuit_qasm_sha256(qc),
            "mutant_qasm_sha256": circuit_qasm_sha256(apply_replacement(qc, 0, replacement)),
        }
        equivalent = dict(slot, slot_id="test.qasm|s1|m1", output_equivalent=True)
        dataset = {"circuits": {"test.qasm": {"plan": saved, "mutants": [
            {"slot": slot, "candidate_covered": True},
            {"slot": equivalent, "candidate_covered": True}]}}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "quantum_circuits").mkdir()
            (root / "quantum_circuits" / "test.qasm").write_text(qasm2.dumps(qc))
            with patch("rq3_matched_batch.ROOT", root), patch("builtins.print"):
                run_circuit(dataset, "test.qasm", root / "records" / "test.qasm.jsonl.gz", SHOTS)
                first = (root / "records" / "test.qasm.jsonl.gz").read_bytes()
                run_circuit(dataset, "test.qasm", root / "records" / "test.qasm.jsonl.gz", SHOTS)
            self.assertEqual((root / "records" / "test.qasm.jsonl.gz").read_bytes(), first)
            merge(dataset, root / "records", root / "records.jsonl.gz")
            records = list(read_records(root / "records.jsonl.gz"))
        self.assertEqual([r["sample"] for r in records], ["correct", "test.qasm|s1|m0"])
        correct, mutant = records
        self.assertEqual(correct["checkpoints"], [[[0, 0], [2, 0]]])
        self.assertEqual([correct["mutation_seed"], correct["changed_gate"]], [None, None])
        self.assertEqual([mutant["mutation_seed"], mutant["changed_gate"], mutant["shots"]], [1, 0, SHOTS])
        for method in METHODS[1:]:
            self.assertFalse(correct["methods"][method]["detected"])
            result = mutant["methods"][method]
            self.assertEqual(result["first_flagged"], [0, 0])
            self.assertEqual([result["loc_hit"], result["loc_precision"]], [True, 1.0])
            self.assertGreater(result["batches"][0]["count1"][0], 0)
        tables = aggregate(dataset, records)
        self.assertEqual(tables["methods"]["projection"]["all"]["detected"], 1)
        self.assertEqual(tables["methods"]["projection"]["misses"], {"all": 0, "candidate_covered": 0})
        self.assertEqual(tables["extra_qubits"]["dynamic_ancilla"]["maximum"], 1)

    def test_merge_with_a_missing_record_file_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                merge({"circuits": {"test.qasm": {}}}, root, root / "records.jsonl.gz")
            self.assertEqual(list(root.iterdir()), [])


class ShippedRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = aggregate(read_dataset(), read_records(RESULTS / "records.jsonl.gz"))

    def test_records_reproduce_the_tables(self):
        text = format_tables(self.result)
        self.assertEqual(text, (RESULTS / "tables.txt").read_text())
        self.assertEqual(json.loads((RESULTS / "tables.json").read_text()),
                         json.loads(json.dumps(self.result)))
        for line in (
            "2,860 mutants, 2,217 candidate-covered, 238 correct circuits, 8,192 shots per batch.",
            "70.9 +/- 4.8% (2,027/2,860)     90.7 +/- 1.6% (2,012/2,217)     0.429 +/- 0.123 (n=2,027)     52.9% (126/238)",
            "70.7 +/- 4.2% (2,019/2,860)     91.1 +/- 1.2% (2,019/2,217)     0.503 +/- 0.131 (n=2,019)     0.0% (0/238)",
            "70.8 +/- 4.4% (2,024/2,860)     91.3 +/- 0.8% (2,024/2,217)     0.502 +/- 0.131 (n=2,024)     0.0% (0/238)",
            "833 of 2,860                    205 of 2,217",
            "841 of 2,860                    198 of 2,217",
            "836 of 2,860                    193 of 2,217",
            "QMon                    1 / 14 / 30.0               1 / 14 / 30.0               10 / 15 / 21",
            "Statistical assertion   21 / 89 / 92.1              1 / 14 / 30.0               0 / 0 / 0",
            "Projection assertion    21 / 89 / 92.1              1 / 14 / 30.0               0 / 0 / 0",
            "Dynamic ancilla         21 / 89 / 92.1              1 / 14 / 30.0               1 / 1 / 1",
            "QMon plans with a single batch: 125 of 238 (52.5%)",
            "3.07 (92.1/30.0)",
            "median 8,192, P75 114,688",
        ):
            self.assertIn(line, text)

    def test_records_cover_every_circuit_and_mutant(self):
        expected = []
        for key, entry in sorted(read_dataset()["circuits"].items()):
            expected.append((key, "correct"))
            expected += [(key, m["slot"]["slot_id"]) for m in entry["mutants"]
                         if not m["slot"]["output_equivalent"]]
        found = [(r["circuit"], r["sample"]) for r in read_records(RESULTS / "records.jsonl.gz")]
        self.assertEqual(found, expected)
        self.assertEqual(len(found), 238 + 2860)


if __name__ == "__main__":
    unittest.main()
