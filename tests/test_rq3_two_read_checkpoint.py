import unittest

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, partial_trace

import rq3_two_read_checkpoint as subject
from rq3_manifest import apply_manifest_slot
from rq3_trajectory_sampler import StateEvolver
from rq3_two_read_run import CIRCUIT_DIR, CORRECT_TAG, DATASET, MUTANT_TAG, read_json

CIRCUIT = "draper_qft_adder_indep_qiskit_2.qasm"


class _Plan:
    def __init__(self, qc, emitted):
        self.qc, self.emitted = qc, emitted


class SecondReadUnitaryTests(unittest.TestCase):
    def setUp(self):
        qc = QuantumCircuit(2)
        qc.ry(0.7, 0)
        qc.rz(0.4, 0)
        qc.h(1)
        qc.rx(1.1, 1)
        self.plan = _Plan(qc, [(1, 0), (3, 1)])
        self.udag = subject.second_read_unitaries(self.plan)

    def test_unitaries_map_the_expected_state_to_zero(self):
        subject.check_second_read_unitaries(self.udag, self.plan)
        state = Statevector(self.plan.qc)
        for (_, qubit), matrix in self.udag.items():
            rho = np.asarray(partial_trace(state, [1 - qubit]).data)
            self.assertGreater(float((matrix @ rho @ matrix.conj().T)[0, 0].real), 1 - 1e-9)
            self.assertTrue(np.allclose(matrix.conj().T @ matrix, np.eye(2), atol=1e-12))

    def test_payload_lists_real_and_imaginary_parts(self):
        payload = subject.unitaries_payload(self.udag)
        self.assertEqual([entry["node"] for entry in payload], [[1, 0], [3, 1]])
        self.assertAlmostEqual(payload[0]["udag"][0][0][0], self.udag[(1, 0)][0, 0].real)
        self.assertAlmostEqual(payload[0]["udag"][0][0][1], self.udag[(1, 0)][0, 0].imag)

    def test_check_rejects_wrong_unitaries(self):
        wrong = dict(self.udag)
        wrong[(1, 0)] = np.eye(2)
        with self.assertRaisesRegex(ValueError, "does not map"):
            subject.check_second_read_unitaries(wrong, self.plan)
        with self.assertRaisesRegex(ValueError, "not unitary"):
            subject.check_second_read_unitaries({(1, 0): np.ones((2, 2))}, self.plan)
        with self.assertRaisesRegex(ValueError, "differ from the mid-circuit checkpoints"):
            subject.check_second_read_unitaries({(1, 0): self.udag[(1, 0)]}, self.plan)

    def test_entangled_checkpoint_is_rejected(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        with self.assertRaisesRegex(ValueError, "not pure"):
            subject.second_read_unitaries(_Plan(qc, [(1, 0)]))


class AddSecondReadsTests(unittest.TestCase):
    def test_second_read_follows_each_replay_block(self):
        mon = QuantumCircuit(3, 2)
        mon.h(0)                 # 0  monitored gate, checkpoint (0, 0)
        mon.measure(0, 0)        # 1  first read
        mon.reset(0)             # 2
        mon.h(0)                 # 3  replay
        mon.cx(0, 1)             # 4  monitored gate, checkpoint (1, 1)
        mon.measure(1, 1)        # 5  first read
        mon.reset(1)             # 6
        mon.h(2)                 # 7  replay on ancilla 2
        mon.cx(2, 1)             # 8  replay
        mon.metadata = {subject.MONITOR_GROUPS_KEY: (
            {"gate_index": 0, "qubits": [0], "ancilla_qubits": [], "replay_data_indices": [3]},
            {"gate_index": 1, "qubits": [1], "ancilla_qubits": [2], "replay_data_indices": [7, 8]},
        )}
        udag = {(0, 0): np.eye(2, dtype=complex), (1, 1): np.array([[0, 1], [1, 0]], dtype=complex)}
        circuit, labels = subject.add_second_reads(mon, [(0, 0), (1, 1)], udag)
        self.assertEqual(labels, [(0, 0, "z"), (0, 0, "a"), (1, 1, "z"), (1, 1, "a")])
        names = [(ci.operation.name, [circuit.find_bit(q).index for q in ci.qubits]) for ci in circuit.data]
        self.assertEqual(names, [
            ("h", [0]), ("measure", [0]), ("reset", [0]), ("h", [0]),
            ("unitary", [0]), ("measure", [0]), ("reset", [0]), ("h", [0]),
            ("cx", [0, 1]), ("measure", [1]), ("reset", [1]), ("h", [2]), ("cx", [2, 1]),
            ("unitary", [1]), ("measure", [1]), ("reset", [1]), ("reset", [2]), ("h", [2]), ("cx", [2, 1]),
        ])
        self.assertEqual(circuit.cregs[-1].name, subject.SECOND_READ_REGISTER)
        self.assertEqual(circuit.num_clbits, 4)

    def test_checkpoint_without_a_read_is_rejected(self):
        mon = QuantumCircuit(1, 1)
        mon.h(0)
        mon.metadata = {subject.MONITOR_GROUPS_KEY: ()}
        with self.assertRaisesRegex(ValueError, "no mid read"):
            subject.add_second_reads(mon, [(0, 0)], {(0, 0): np.eye(2)})


class DecisionTests(unittest.TestCase):
    def test_read_rules(self):
        self.assertTrue(subject.read_flag("second", 1, 512, 0.0, 1e-3))
        self.assertFalse(subject.read_flag("second", 0, 512, 0.0, 1e-3))
        self.assertTrue(subject.read_flag("first", 1, 512, 0.0, 1e-3))
        self.assertTrue(subject.read_flag("final", 511, 512, 1.0, 1e-3))
        self.assertFalse(subject.read_flag("final", 256, 512, 0.5, 1e-3))
        self.assertTrue(subject.read_flag("first", 400, 512, 0.5, 1e-3))
        self.assertFalse(subject.read_flag("first", 290, 512, 0.5, 1e-3))

    def test_earliest_flagged_checkpoint_gives_the_suspect_gates(self):
        cone = {(2, 0): {0, 2}, (3, 1): {1, 3}, (5, 0): {0, 2, 4, 5}}
        reads = [{"node": [5, 0], "flag": True}, {"node": [3, 1], "flag": True}, {"node": [2, 0], "flag": False}]
        self.assertEqual(subject.decision(reads, [1], cone), {
            "detected": True, "first_flagged": [3, 1], "suspect_gates": [1, 3], "loc_hit": True,
            "loc_precision": 0.5})
        self.assertEqual(subject.decision(reads, [4], cone)["loc_precision"], 0.0)
        self.assertEqual(subject.decision(reads[2:], [1], cone), {
            "detected": False, "first_flagged": None, "suspect_gates": [], "loc_hit": False,
            "loc_precision": 0.0})

    def test_multi_fault_localization(self):
        cone = {(2, 0): {0, 2}, (3, 1): {1, 3}, (5, 0): {0, 2, 4, 5}}
        reads = [{"node": [2, 0], "flag": False}, {"node": [3, 1], "flag": True}, {"node": [5, 0], "flag": True}]
        self.assertEqual(subject.multi_fault_localization(reads, [4, 1], cone),
                         {"covered_faults": [1, 4], "loc_any": True, "loc_all": True})
        self.assertEqual(subject.multi_fault_localization(reads, [4, 9], cone),
                         {"covered_faults": [4], "loc_any": False, "loc_all": False})
        self.assertEqual(subject.multi_fault_localization(reads[:1], [0], cone),
                         {"covered_faults": [0], "loc_any": False, "loc_all": False})


class ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entry = read_json(DATASET)["circuits"][CIRCUIT]
        cls.qc = QuantumCircuit.from_qasm_file(CIRCUIT_DIR / CIRCUIT)
        cls.plan = subject.CheckpointPlan(cls.qc, CIRCUIT, cls.entry["plan"])
        cls.udag = subject.second_read_unitaries(cls.plan)
        cls.evolver = StateEvolver(1)
        cls.slot = next(m["slot"] for m in cls.entry["mutants"]
                        if m["deployment_covered"] and not m["slot"]["output_equivalent"])

    def _run(self, tested, tag):
        return subject.execute_sample(tested, self.plan, tag, self.udag, shots=256, evolver=self.evolver)

    def test_plan_matches_the_stored_deployment(self):
        self.assertEqual(self.plan.emitted, [(0, 1), (1, 1)])
        self.assertEqual(self.plan.lastgate, [(1, 0), (2, 1)])
        self.assertEqual(self.plan.cone[(1, 1)], {0, 1})

    def test_replay_uses_the_gates_of_the_circuit_under_test(self):
        tested = apply_manifest_slot(self.qc, self.slot)
        gate = self.slot["gate"]
        operations, changed = subject.bind_replay(self.plan, tested)
        self.assertEqual(changed, [gate])
        mon = subject.build_batch(tested, self.plan, operations, 0)
        replayed = 0
        for group in mon.metadata[subject.MONITOR_GROUPS_KEY]:
            for source, index in zip(group["replay_source_gate_indices"], group["replay_data_indices"]):
                self.assertEqual(mon.data[index].operation.name, tested.data[source].operation.name)
                self.assertEqual(list(mon.data[index].operation.params), list(tested.data[source].operation.params))
                replayed += source == gate
        self.assertGreater(replayed, 0)

    def test_correct_circuit_record(self):
        record = self._run(self.qc, CORRECT_TAG)
        self.assertEqual(sorted(record), [
            "alpha_read", "batches", "changed_gates", "detected", "family_size", "first_flagged",
            "loc_hit", "loc_precision", "reads", "status", "suspect_gates"])
        self.assertEqual((record["status"], record["changed_gates"], record["family_size"]), ("complete", [], 6))
        self.assertEqual(record["alpha_read"], 0.01 / 6)
        self.assertEqual([(tuple(r["node"]), r["read"]) for r in record["reads"]], [
            ((0, 1), "first"), ((0, 1), "second"), ((1, 1), "first"), ((1, 1), "second"),
            ((1, 0), "final"), ((2, 1), "final")])
        self.assertEqual(sorted(record["batches"][0]), ["batch", "qubits", "seed", "shot_table_sha256"])
        self.assertTrue(all(r["count1"] == 0 and r["p1_expected"] == 0.0
                            for r in record["reads"] if r["read"] == "second"))
        self.assertTrue(all(r["shots"] == 256 for r in record["reads"]))
        self.assertEqual(record, self._run(self.qc, CORRECT_TAG))

    def test_covered_mutant_is_detected_and_located(self):
        tested = apply_manifest_slot(self.qc, self.slot)
        record = self._run(tested, MUTANT_TAG.format(slot=self.slot["slot_id"]))
        self.assertEqual(record["changed_gates"], [self.slot["gate"]])
        self.assertTrue(record["detected"])
        self.assertTrue(record["loc_hit"])
        self.assertEqual(record["suspect_gates"], sorted(self.plan.cone[tuple(record["first_flagged"])]))
        self.assertEqual(record["loc_precision"], 1 / len(record["suspect_gates"]))

    def test_changed_operands_are_rejected(self):
        other = QuantumCircuit(self.qc.num_qubits, self.qc.num_clbits)
        with self.assertRaisesRegex(ValueError, "layout differs"):
            subject.validate_layout(self.qc, other)


if __name__ == "__main__":
    unittest.main()
