import hashlib
import unittest

import numpy as np
from qiskit import QuantumCircuit

import rq3_trajectory_sampler as subject


def _sample(circuit, labels, finals=(), shots=512, seed=7):
    return subject.sample_joint_trajectory_dfs(
        circuit, event_labels=labels, final_nodes=finals, shots=shots, seed=seed,
        evolver=subject.StateEvolver(1))


class MeasurementPlanTests(unittest.TestCase):
    def test_reads_resets_and_segments_keep_circuit_order(self):
        circuit = QuantumCircuit(3, 2)
        circuit.h(0)
        circuit.measure(0, 0)
        circuit.reset(0)
        circuit.h(0)
        circuit.reset(2)
        circuit.cx(0, 1)
        circuit.measure(1, 1)
        plan, read_qubits, reasons = subject.measurement_plan(circuit)
        self.assertEqual([kind for kind, _ in plan], ["segment", "mid", "segment", "reset", "segment"])
        self.assertEqual(plan[3][1], (2,))
        self.assertEqual(read_qubits, [0])
        self.assertEqual(reasons, [])

    def test_gate_after_a_final_measurement_is_reported(self):
        circuit = QuantumCircuit(1, 1)
        circuit.measure(0, 0)
        circuit.h(0)
        self.assertEqual(subject.measurement_plan(circuit)[2], ["nonterminal-final-measurement"])


class SamplerTests(unittest.TestCase):
    def test_product_state_read_follows_its_probability(self):
        circuit = QuantumCircuit(1, 1)
        circuit.ry(2 * np.arcsin(np.sqrt(0.25)), 0)
        circuit.measure(0, 0)
        circuit.reset(0)
        result = _sample(circuit, [(0, 0, "z")])
        self.assertTrue(result["complete"])
        self.assertEqual(result["event_order"], [(0, 0, "z")])
        self.assertLess(abs(result["counts"][(0, 0, "z")] - 128), 40)

    def test_same_seed_gives_the_same_shot_table(self):
        circuit = QuantumCircuit(1, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        circuit.reset(0)
        first, again = _sample(circuit, [(0, 0, "z")]), _sample(circuit, [(0, 0, "z")])
        other = _sample(circuit, [(0, 0, "z")], seed=8)
        self.assertEqual(first["shot_table_sha256"], again["shot_table_sha256"])
        self.assertNotEqual(first["shot_table_sha256"], other["shot_table_sha256"])

    def test_hash_covers_labels_and_packed_outcomes(self):
        circuit = QuantumCircuit(2, 2)
        circuit.h(0)
        circuit.measure(0, 0)
        circuit.reset(0)
        circuit.x(1)
        circuit.measure(1, 1)
        result = _sample(circuit, [(0, 0, "z")], finals=[(2, 1)])
        digest = hashlib.sha256()
        for label, text in (((0, 0, "z"), "0:0:z"), ((2, 1), "2:1")):
            digest.update(text.encode("ascii"))
            digest.update(np.packbits(result["shot_table"][label]).tobytes())
        self.assertEqual(result["shot_table_sha256"], digest.hexdigest())
        self.assertEqual(result["counts"][(2, 1)], 512)

    def test_entangled_read_splits_shots_by_outcome(self):
        circuit = QuantumCircuit(2, 2)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.measure(0, 0)
        circuit.reset(0)
        circuit.measure(1, 1)
        result = _sample(circuit, [(1, 0, "z")], finals=[(1, 1)])
        self.assertTrue(result["complete"])
        np.testing.assert_array_equal(result["shot_table"][(1, 0, "z")], result["shot_table"][(1, 1)])
        self.assertLess(abs(result["counts"][(1, 1)] - 256), 60)

    def test_second_read_after_reset_and_replay_is_independent_of_the_first(self):
        circuit = QuantumCircuit(1, 2)
        circuit.h(0)
        circuit.measure(0, 0)
        circuit.reset(0)
        circuit.h(0)
        circuit.h(0)
        circuit.measure(0, 1)
        circuit.reset(0)
        result = _sample(circuit, [(0, 0, "z"), (0, 0, "a")])
        self.assertEqual(result["counts"][(0, 0, "a")], 0)
        self.assertLess(abs(result["counts"][(0, 0, "z")] - 256), 60)

    def test_reset_of_an_entangled_qubit_is_incomplete(self):
        circuit = QuantumCircuit(2, 1)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.reset(1)
        circuit.measure(0, 0)
        result = _sample(circuit, [], finals=[(1, 0)])
        self.assertFalse(result["complete"])
        self.assertIsNone(result["shot_table_sha256"])
        self.assertTrue(result["reasons"][0].startswith("reset-entangled:1"))

    def test_labels_must_match_the_reads(self):
        circuit = QuantumCircuit(1, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        circuit.reset(0)
        self.assertEqual(_sample(circuit, [])["reasons"], ["event-label-count:0!=1"])
        self.assertEqual(_sample(circuit, [(0, 1, "z")])["reasons"], ["event-label-qubit:0:1:z!=q0"])


if __name__ == "__main__":
    unittest.main()
