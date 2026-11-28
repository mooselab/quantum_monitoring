import contextlib
import io
import json
import unittest

from qiskit.quantum_info import Operator

import rq4_noise_circuits as subject
import rq4_small_angle
from rq3_two_read_checkpoint import SECOND_READ_REGISTER
from rq4_noise_model import load_profile, simulate
from rq4_noise_tests import read_counts

SMALL = "draper_qft_adder_indep_qiskit_2.qasm"


def _load(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return subject.load_circuit(name)


def _executions(circuit, plan, method):
    with contextlib.redirect_stdout(io.StringIO()):
        return subject.executions(circuit, plan, method)


class CircuitListTests(unittest.TestCase):
    def test_circuit_list_follows_the_selection_rule(self):
        names = subject.read_circuit_list()
        self.assertEqual(len(names), 100)
        self.assertEqual(names, subject.select_circuits())
        sweep = subject.read_circuit_list(rq4_small_angle.CIRCUITS)
        self.assertEqual(len(sweep), 14)
        self.assertLessEqual(set(sweep), set(names))


class ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qc, cls.plan, cls.entries = _load(SMALL)
        cls.mids = subject.mid_nodes(cls.plan)
        cls.units = {m: _executions(cls.qc, cls.plan, m) for m in subject.METHODS}

    def test_family_sizes(self):
        self.assertEqual(self.plan.nodes, [(0, 1), (1, 0), (1, 1), (2, 1)])
        self.assertEqual(self.mids, [(0, 1), (1, 1)])
        self.assertEqual(subject.family_size(self.plan, "qmon"), 2 * 2 + 2)
        for method in subject.METHODS[1:]:
            self.assertEqual(subject.family_size(self.plan, method), 4)

    def test_no_circuit_has_barriers(self):
        for units in self.units.values():
            for unit in units:
                self.assertNotIn("barrier", unit["circuit"].count_ops())

    def test_qmon_batch_has_first_and_second_reads(self):
        (unit,) = self.units["qmon"]
        self.assertEqual(unit["nodes"], [[0, 1], [1, 0], [1, 1], [2, 1], [0, 1], [1, 1]])
        self.assertEqual(unit["reads"], ["first", "final", "first", "final", "second", "second"])
        self.assertEqual(len(set(unit["bits"])), 6)
        circuit = unit["circuit"]
        self.assertEqual(circuit.num_qubits, self.qc.num_qubits + 1)
        self.assertEqual(circuit.count_ops()["measure"], 6)
        self.assertEqual(circuit.count_ops()["unitary"], 2)
        second = next(r for r in circuit.cregs if r.name == SECOND_READ_REGISTER)
        self.assertEqual([circuit.find_bit(c).index for c in second], unit["bits"][4:])

    def test_original_circuit_passes_every_second_read_without_noise(self):
        (unit,) = self.units["qmon"]
        counts = simulate(unit["circuit"], load_profile(), 0, 256, 5)
        observed = read_counts(counts, unit["circuit"].num_clbits, unit["bits"], 256)["count1"]
        self.assertEqual(observed[4:], [0, 0])
        for count, node in zip(observed[:4], unit["nodes"][:4]):
            self.assertLess(abs(count / 256 - self.plan.p1[tuple(node)]), 0.15)

    def test_statistical_runs_one_prefix_per_checkpoint(self):
        units = self.units["statistical"]
        self.assertEqual([u["nodes"] for u in units], [[list(n)] for n in self.plan.nodes])
        for unit, node in zip(units, self.plan.nodes):
            ops = unit["circuit"].count_ops()
            self.assertEqual(ops["measure"], 1)
            self.assertEqual(sum(ops.values()) - 1, node[0] + 1)

    def test_assertion_batches_test_every_checkpoint_once(self):
        for method, extra in (("projection", 0), ("dynamic_ancilla", 1)):
            (unit,) = self.units[method]
            self.assertEqual(unit["nodes"], [list(n) for n in self.plan.nodes])
            self.assertEqual(unit["bits"], [0, 1, 2, 3])
            self.assertEqual(unit["circuit"].num_qubits, self.qc.num_qubits + extra)
            self.assertEqual(unit["circuit"].count_ops()["measure"], 4)
        self.assertEqual(self.units["dynamic_ancilla"][0]["circuit"].count_ops()["reset"], 4)

    def test_replay_uses_the_gates_of_the_circuit_under_test(self):
        mutants = subject.mutant_circuits(self.qc, SMALL, self.entries)
        self.assertEqual(len(mutants), 12)
        slot = self.entries[0]["slot"]
        (unit,) = _executions(mutants[0]["circuit"], self.plan, "qmon")
        self.assertEqual(unit["nodes"], self.units["qmon"][0]["nodes"])
        self.assertEqual(unit["bits"], self.units["qmon"][0]["bits"])
        original, tested = self.units["qmon"][0]["circuit"], unit["circuit"]
        changed = [i for i, (a, b) in enumerate(zip(original.data, tested.data, strict=True))
                   if a.operation != b.operation]
        # The changed gate 0, then its copy in both replays of the checkpoints (0, 1) and (1, 1).
        self.assertEqual(slot["gate"], 0)
        self.assertEqual(changed, [0, 3, 7, 11, 17])
        for i in changed:
            self.assertEqual(tested.data[i].operation.name, slot["replacement"]["name"])
            self.assertEqual(tested.data[i].operation.params, slot["replacement"]["params"])

    def test_stored_unitaries_are_checked(self):
        qc, plan, _ = _load(SMALL)
        payload = subject.plan_unitaries_payload(plan)
        self.assertEqual([tuple(item["node"]) for item in payload], subject.mid_nodes(plan))
        subject.use_unitaries_payload(plan, payload)
        wrong = [dict(payload[0], udag=[[[0.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 0.0]]]), payload[1]]
        with self.assertRaises(ValueError):
            subject.use_unitaries_payload(plan, wrong)
        with self.assertRaises(ValueError):
            subject.use_unitaries_payload(plan, payload[:1])

    def test_stored_templates_are_checked(self):
        qc, plan, _ = _load(SMALL)
        payload = subject.plan_templates_payload(plan)
        self.assertEqual([tuple(item["node"]) for item in payload], plan.nodes)
        qc, plan, _ = _load(SMALL)
        subject.use_templates_payload(plan, json.loads(json.dumps(payload)))
        (unit,) = _executions(qc, plan, "dynamic_ancilla")
        self.assertEqual(unit["circuit"], self.units["dynamic_ancilla"][0]["circuit"])
        for gates in (payload[0]["gates"][1:], [["h", 0]] + payload[0]["gates"],
                      [["cx", 0, 1]] * 2 + payload[0]["gates"]):
            with self.assertRaises(ValueError):
                subject.use_templates_payload(plan, [dict(payload[0], gates=gates)] + payload[1:])
        with self.assertRaises(ValueError):
            subject.use_templates_payload(plan, payload[:1])


class KakTemplateTests(unittest.TestCase):
    def test_template_keeps_the_unitary_with_one_cx(self):
        qc, plan, _ = _load("realamprandom_indep_qiskit_3.qasm")
        node = plan.nodes[0]
        original = plan.template("dynamic_ancilla", node)
        template = subject.kak_template(original)
        self.assertEqual(template.count_ops()["cx"], 1)
        self.assertEqual([i.operation.name for i in template.data[-2:]], ["measure", "reset"])

        def body(circuit):
            out = circuit.copy_empty_like()
            for inst in circuit.data:
                if inst.operation.name not in ("measure", "reset"):
                    out.append(inst.operation, inst.qubits, inst.clbits)
            return Operator(out)

        self.assertTrue(body(original).equiv(body(template)))
        (unit,) = _executions(qc, plan, "dynamic_ancilla")
        self.assertEqual(unit["circuit"].count_ops()["cx"], len(plan.nodes) + qc.count_ops()["cx"])


if __name__ == "__main__":
    unittest.main()
