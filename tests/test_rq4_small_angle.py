import contextlib
import io
import json
import unittest
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RXGate, RYGate, RZGate
from qiskit.quantum_info import Operator

import rq4_noise_circuits
import rq4_small_angle as subject

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "results" / "rq4_small_angle" / "config.json"
CIRCUIT = "realamprandom_indep_qiskit_4.qasm"


class SiteSelectionTests(unittest.TestCase):
    def setUp(self):
        self.qc = QuantumCircuit(2)
        self.qc.ry(0.1, 0)      # 0
        self.qc.rx(0.2, 1)      # 1
        self.qc.cx(0, 1)        # 2
        self.qc.rz(0.3, 1)      # 3
        self.qc.ry(0.4, 0)      # 4
        self.qc.ry(0.5, 1)      # 5

    def test_first_middle_and_last_rotation_without_deployed_rotations(self):
        sites = subject.select_sites(self.qc, [], [])
        self.assertEqual([s["gate_index"] for s in sites], [0, 3, 5])
        self.assertEqual([s["gate_name"] for s in sites], ["ry", "rz", "ry"])

    def test_deployed_rotations_then_last_rotation_outside_their_cones(self):
        sites = subject.select_sites(self.qc, [(0, 0), (1, 1)], [(0, 0), (1, 1)])
        self.assertEqual([s["gate_index"] for s in sites], [0, 1, 5])
        self.assertEqual([s["candidate_covered"] for s in sites], [True, True, False])

    def test_fewer_than_three_rotations_are_rejected(self):
        qc = QuantumCircuit(1)
        qc.ry(0.1, 0)
        qc.rx(0.1, 0)
        with self.assertRaises(ValueError):
            subject.select_sites(qc, [], [])


class VariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with contextlib.redirect_stdout(io.StringIO()):
            cls.qc, cls.plan, _ = rq4_noise_circuits.load_circuit(CIRCUIT)
        cls.variants = subject.variants(cls.qc, cls.plan, CIRCUIT)

    def test_variants_match_the_run_configuration(self):
        stored = json.loads(CONFIG.read_text())["samples"][CIRCUIT]
        self.assertEqual([v["metadata"] for v in self.variants], stored)
        self.assertEqual(len(self.variants), 3 * (2 * 5 + 2))

    def test_every_variant_changes_one_instruction(self):
        for variant in self.variants:
            meta, circuit = variant["metadata"], variant["circuit"]
            changed = [i for i, (a, b) in enumerate(zip(self.qc.data, circuit.data)) if a != b]
            self.assertEqual(changed, [meta["gate_index"]])
            self.assertEqual(len(circuit.data), len(self.qc.data))

    def test_parameter_fault_adds_delta_to_the_angle(self):
        variant = next(v for v in self.variants if v["metadata"]["fault"] == "parameter")
        index, delta = variant["metadata"]["gate_index"], variant["metadata"]["delta_rad"]
        old = float(self.qc.data[index].operation.params[0])
        new = float(variant["circuit"].data[index].operation.params[0])
        self.assertAlmostEqual(new - old, delta, places=12)
        self.assertEqual(abs(delta), 0.02)

    def test_phase_fault_is_rz_after_the_rotation(self):
        gates = {"rx": RXGate, "ry": RYGate}
        for variant in self.variants:
            meta = variant["metadata"]
            if meta["fault"] != "phase":
                continue
            theta = float(self.qc.data[meta["gate_index"]].operation.params[0])
            expected = Operator(RZGate(meta["delta_rad"])) @ Operator(gates[meta["gate_name"]](theta))
            actual = Operator(variant["circuit"].data[meta["gate_index"]].operation)
            self.assertTrue(actual.equiv(expected))

    def test_rx_phase_fault(self):
        qc = QuantumCircuit(1)
        for angle in (0.3, 0.7, 1.1):
            qc.rx(angle, 0)
        plan = type("Plan", (), {"nodes": []})()
        variants = subject.variants(qc, plan, "rx")
        phase = [v for v in variants if v["metadata"]["fault"] == "phase"]
        self.assertEqual(len(variants), 36)
        self.assertEqual(len(phase), 6)
        for variant in phase:
            index, delta = variant["metadata"]["gate_index"], variant["metadata"]["delta_rad"]
            theta = float(qc.data[index].operation.params[0])
            expected = Operator(RZGate(delta)) @ Operator(RXGate(theta))
            self.assertTrue(Operator(variant["circuit"].data[index].operation).equiv(expected))
            self.assertFalse(np.allclose(Operator(variant["circuit"]).data, Operator(qc).data))


if __name__ == "__main__":
    unittest.main()
